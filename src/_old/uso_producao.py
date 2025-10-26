# uso_producao.py
# Exemplo simples para uso em produção - predições individuais

from model_manager import GerenciadorModelos
import json

class PreditorTrades:
    """
    Classe simples para fazer predições de trades em produção
    """
    
    def __init__(self, modelos_dir: str = "modelos"):
        """
        Inicializa o preditor
        
        Args:
            modelos_dir: Diretório onde estão os modelos
        """
        self.gerenciador = GerenciadorModelos(modelos_dir)
        self.modelos_carregados = []
        
        # Carregar automaticamente os melhores modelos
        self._carregar_modelos_iniciais()
    
    def _carregar_modelos_iniciais(self, num_modelos: int = 3):
        """Carrega os melhores modelos automaticamente"""
        print(f"🔧 Carregando {num_modelos} melhores modelos...")
        self.modelos_carregados = self.gerenciador.carregar_melhores_modelos(num_modelos)
        
        if self.modelos_carregados:
            print(f"✅ {len(self.modelos_carregados)} modelos carregados:")
            for nome in self.modelos_carregados:
                info = self.gerenciador.obter_info_modelo(nome)
                if info:
                    print(f"   - {nome}: {info['core_inicial']} (Score: {info['score']:.6f})")
        else:
            print("⚠️  Nenhum modelo foi carregado!")
    
    def predizer_trade(self, dados_trade: dict, usar_consenso: bool = True) -> dict:
        """
        Faz predição para um trade individual
        
        Args:
            dados_trade: Dicionário com dados do trade
            usar_consenso: Se deve usar consenso de modelos
        
        Returns:
            Dicionário com resultado da predição
        """
        if not self.modelos_carregados:
            return {
                'sucesso': False,
                'erro': 'Nenhum modelo carregado'
            }
        
        try:
            if usar_consenso:
                # Usar consenso de todos os modelos
                resultado = self.gerenciador.predizer_trade_consenso(
                    dados_trade, 
                    metodo_consenso='peso_score'
                )
                
                if 'erro' in resultado:
                    return {
                        'sucesso': False,
                        'erro': resultado['erro']
                    }
                
                return {
                    'sucesso': True,
                    'predicao': resultado['predicao_consenso'],
                    'sinal': 'COMPRA' if resultado['predicao_consenso'] > 0 else 'VENDA' if resultado['predicao_consenso'] < 0 else 'NEUTRO',
                    'confianca': abs(resultado['predicao_consenso']),
                    'num_modelos': resultado['num_modelos'],
                    'desvio_padrao': resultado['desvio_padrao'],
                    'metodo': 'consenso_peso_score'
                }
            else:
                # Usar apenas o melhor modelo
                melhor_modelo = self.modelos_carregados[0]
                resultado = self.gerenciador.predizer_trade(melhor_modelo, dados_trade)
                
                if 'erro' in resultado:
                    return {
                        'sucesso': False,
                        'erro': resultado['erro']
                    }
                
                return {
                    'sucesso': True,
                    'predicao': resultado['predicao_final'],
                    'sinal': 'COMPRA' if resultado['predicao_final'] > 0 else 'VENDA' if resultado['predicao_final'] < 0 else 'NEUTRO',
                    'confianca': abs(resultado['predicao_final']),
                    'modelo_usado': melhor_modelo,
                    'score_modelo': resultado['score'],
                    'metodo': 'modelo_individual'
                }
                
        except Exception as e:
            return {
                'sucesso': False,
                'erro': str(e)
            }
    
    def predizer_trade_modelo_especifico(self, dados_trade: dict, nome_modelo: str) -> dict:
        """
        Faz predição usando um modelo específico
        
        Args:
            dados_trade: Dados do trade
            nome_modelo: Nome do modelo a ser usado
        
        Returns:
            Resultado da predição
        """
        if nome_modelo not in self.gerenciador.modelos_carregados:
            return {
                'sucesso': False,
                'erro': f'Modelo {nome_modelo} não está carregado'
            }
        
        try:
            resultado = self.gerenciador.predizer_trade(nome_modelo, dados_trade)
            
            if 'erro' in resultado:
                return {
                    'sucesso': False,
                    'erro': resultado['erro']
                }
            
            return {
                'sucesso': True,
                'predicao': resultado['predicao_final'],
                'sinal': 'COMPRA' if resultado['predicao_final'] > 0 else 'VENDA' if resultado['predicao_final'] < 0 else 'NEUTRO',
                'confianca': abs(resultado['predicao_final']),
                'modelo_usado': nome_modelo,
                'score_modelo': resultado['score'],
                'core_inicial': resultado['core_inicial'],
                'metodo': 'modelo_especifico'
            }
            
        except Exception as e:
            return {
                'sucesso': False,
                'erro': str(e)
            }
    
    def listar_modelos_disponiveis(self) -> list:
        """Lista os modelos carregados"""
        return self.gerenciador.listar_modelos_carregados()
    
    def carregar_modelo_adicional(self, timestamp: str, rank: int = 0) -> str:
        """Carrega um modelo adicional"""
        nome_modelo = self.gerenciador.carregar_modelo(timestamp, rank)
        if nome_modelo:
            self.modelos_carregados.append(nome_modelo)
        return nome_modelo

# ===========================
# Exemplo de uso simples
# ===========================

def exemplo_uso_simples():
    """Exemplo simples de uso em produção"""
    
    # Criar preditor
    preditor = PreditorTrades()
    
    # Dados de exemplo de um trade
    dados_trade = {
        'rsi_14': 65.5,
        'rsi_21': 58.2,
        'macd': 0.15,
        'macd_signal': 0.12,
        'bb_upper': 1.0250,
        'bb_lower': 1.0150,
        'bb_middle': 1.0200,
        'atr_14': 0.0025,
        'volume': 1000000,
        'price': 1.0200,
        'stoch_k': 75.5,
        'stoch_d': 70.2,
        'ema_9': 1.0210,
        'ema_21': 1.0190,
        'sma_50': 1.0180,
        'sma_200': 1.0160
    }
    
    print("🎯 EXEMPLO DE USO SIMPLES")
    print("=" * 50)
    
    # Predição com consenso
    print("\n📊 Predição com consenso de modelos:")
    resultado_consenso = preditor.predizer_trade(dados_trade, usar_consenso=True)
    
    if resultado_consenso['sucesso']:
        print(f"✅ Predição: {resultado_consenso['predicao']:.6f}")
        print(f"🎯 Sinal: {resultado_consenso['sinal']}")
        print(f"📈 Confiança: {resultado_consenso['confianca']:.6f}")
        print(f"🤝 Modelos: {resultado_consenso['num_modelos']}")
        print(f"📊 Desvio: {resultado_consenso['desvio_padrao']:.6f}")
    else:
        print(f"❌ Erro: {resultado_consenso['erro']}")
    
    # Predição com modelo individual
    print("\n🤖 Predição com modelo individual:")
    resultado_individual = preditor.predizer_trade(dados_trade, usar_consenso=False)
    
    if resultado_individual['sucesso']:
        print(f"✅ Predição: {resultado_individual['predicao']:.6f}")
        print(f"🎯 Sinal: {resultado_individual['sinal']}")
        print(f"📈 Confiança: {resultado_individual['confianca']:.6f}")
        print(f"🤖 Modelo: {resultado_individual['modelo_usado']}")
        print(f"📊 Score: {resultado_individual['score_modelo']:.6f}")
    else:
        print(f"❌ Erro: {resultado_individual['erro']}")
    
    # Predição com modelo específico
    if preditor.modelos_carregados:
        print(f"\n🎯 Predição com modelo específico ({preditor.modelos_carregados[0]}):")
        resultado_especifico = preditor.predizer_trade_modelo_especifico(
            dados_trade, 
            preditor.modelos_carregados[0]
        )
        
        if resultado_especifico['sucesso']:
            print(f"✅ Predição: {resultado_especifico['predicao']:.6f}")
            print(f"🎯 Sinal: {resultado_especifico['sinal']}")
            print(f"📈 Confiança: {resultado_especifico['confianca']:.6f}")
            print(f"🤖 Modelo: {resultado_especifico['modelo_usado']}")
            print(f"📊 Score: {resultado_especifico['score_modelo']:.6f}")
            print(f"🔧 Core: {resultado_especifico['core_inicial']}")
        else:
            print(f"❌ Erro: {resultado_especifico['erro']}")

def exemplo_uso_api():
    """Exemplo de como usar como uma API simples"""
    
    # Inicializar preditor (fazer apenas uma vez)
    preditor = PreditorTrades()
    
    # Função para processar trade (chamada a cada trade)
    def processar_trade_api(dados_trade: dict, usar_consenso: bool = True):
        """
        Função para ser chamada a cada trade em tempo real
        
        Args:
            dados_trade: Dados do trade
            usar_consenso: Se deve usar consenso
        
        Returns:
            Resultado da predição
        """
        return preditor.predizer_trade(dados_trade, usar_consenso)
    
    # Exemplo de uso
    dados_exemplo = {
        'rsi_14': 70.0,
        'rsi_21': 65.0,
        'macd': 0.20,
        'macd_signal': 0.15,
        'bb_upper': 1.0260,
        'bb_lower': 1.0140,
        'bb_middle': 1.0200,
        'atr_14': 0.0030,
        'volume': 1500000,
        'price': 1.0220
    }
    
    # Simular chamada da API
    resultado = processar_trade_api(dados_exemplo, usar_consenso=True)
    
    print("\n🌐 EXEMPLO DE USO COMO API")
    print("=" * 50)
    print(f"📊 Dados de entrada: {len(dados_exemplo)} features")
    print(f"🎯 Resultado: {resultado}")
    
    if resultado['sucesso']:
        print(f"✅ Trade processado com sucesso!")
        print(f"🎯 Sinal: {resultado['sinal']}")
        print(f"📈 Predição: {resultado['predicao']:.6f}")
    else:
        print(f"❌ Erro no processamento: {resultado['erro']}")

if __name__ == "__main__":
    exemplo_uso_simples()
    exemplo_uso_api()
