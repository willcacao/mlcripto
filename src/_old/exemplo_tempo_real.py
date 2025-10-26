# exemplo_tempo_real.py
# Exemplo prático de uso do gerenciador de modelos em tempo real

import json
import time
import random
from model_manager import GerenciadorModelos

class SimuladorTradesTempoReal:
    """
    Simulador de trades em tempo real usando o gerenciador de modelos
    """
    
    def __init__(self, gerenciador: GerenciadorModelos):
        self.gerenciador = gerenciador
        self.trades_simulados = []
        self.estatisticas = {
            'total_trades': 0,
            'predicoes_positivas': 0,
            'predicoes_negativas': 0,
            'acuracia_consenso': 0.0
        }
    
    def gerar_dados_trade_simulados(self) -> dict:
        """
        Gera dados simulados de um trade para teste
        """
        return {
            'rsi_14': random.uniform(20, 80),
            'rsi_21': random.uniform(20, 80),
            'macd': random.uniform(-0.5, 0.5),
            'macd_signal': random.uniform(-0.5, 0.5),
            'bb_upper': random.uniform(1.0100, 1.0300),
            'bb_lower': random.uniform(1.0100, 1.0300),
            'bb_middle': random.uniform(1.0150, 1.0250),
            'atr_14': random.uniform(0.0010, 0.0050),
            'volume': random.randint(500000, 2000000),
            'price': random.uniform(1.0150, 1.0250),
            'stoch_k': random.uniform(0, 100),
            'stoch_d': random.uniform(0, 100),
            'ema_9': random.uniform(1.0150, 1.0250),
            'ema_21': random.uniform(1.0150, 1.0250),
            'sma_50': random.uniform(1.0150, 1.0250),
            'sma_200': random.uniform(1.0150, 1.0250)
        }
    
    def processar_trade_tempo_real(self, dados_trade: dict, 
                                 usar_consenso: bool = True,
                                 metodo_consenso: str = 'peso_score') -> dict:
        """
        Processa um trade em tempo real e retorna as predições
        
        Args:
            dados_trade: Dados do trade
            usar_consenso: Se deve usar consenso de múltiplos modelos
            metodo_consenso: Método de consenso ('media', 'mediana', 'peso_score')
        
        Returns:
            Dicionário com resultados da predição
        """
        timestamp = time.time()
        
        try:
            if usar_consenso:
                # Usar consenso de todos os modelos carregados
                resultado = self.gerenciador.predizer_trade_consenso(
                    dados_trade, 
                    metodo_consenso=metodo_consenso
                )
                
                if 'erro' in resultado:
                    return {
                        'timestamp': timestamp,
                        'sucesso': False,
                        'erro': resultado['erro'],
                        'dados_trade': dados_trade
                    }
                
                # Determinar sinal baseado na predição
                predicao = resultado['predicao_consenso']
                sinal = 'COMPRA' if predicao > 0 else 'VENDA' if predicao < 0 else 'NEUTRO'
                confianca = abs(predicao)
                
                resultado_final = {
                    'timestamp': timestamp,
                    'sucesso': True,
                    'predicao_consenso': predicao,
                    'sinal': sinal,
                    'confianca': confianca,
                    'metodo_consenso': metodo_consenso,
                    'num_modelos': resultado['num_modelos'],
                    'desvio_padrao': resultado['desvio_padrao'],
                    'estatisticas': resultado['estatisticas'],
                    'predicoes_individuals': resultado['predicoes_individuals'],
                    'dados_trade': dados_trade
                }
                
            else:
                # Usar apenas o melhor modelo
                modelos_carregados = list(self.gerenciador.modelos_carregados.keys())
                if not modelos_carregados:
                    return {
                        'timestamp': timestamp,
                        'sucesso': False,
                        'erro': 'Nenhum modelo carregado',
                        'dados_trade': dados_trade
                    }
                
                melhor_modelo = modelos_carregados[0]  # Assumindo que o primeiro é o melhor
                resultado = self.gerenciador.predizer_trade(melhor_modelo, dados_trade)
                
                if 'erro' in resultado:
                    return {
                        'timestamp': timestamp,
                        'sucesso': False,
                        'erro': resultado['erro'],
                        'dados_trade': dados_trade
                    }
                
                predicao = resultado['predicao_final']
                sinal = 'COMPRA' if predicao > 0 else 'VENDA' if predicao < 0 else 'NEUTRO'
                confianca = abs(predicao)
                
                resultado_final = {
                    'timestamp': timestamp,
                    'sucesso': True,
                    'predicao_individual': predicao,
                    'modelo_usado': melhor_modelo,
                    'sinal': sinal,
                    'confianca': confianca,
                    'score_modelo': resultado['score'],
                    'dados_trade': dados_trade
                }
            
            # Atualizar estatísticas
            self.estatisticas['total_trades'] += 1
            if predicao > 0:
                self.estatisticas['predicoes_positivas'] += 1
            elif predicao < 0:
                self.estatisticas['predicoes_negativas'] += 1
            
            return resultado_final
            
        except Exception as e:
            return {
                'timestamp': timestamp,
                'sucesso': False,
                'erro': str(e),
                'dados_trade': dados_trade
            }
    
    def simular_sessao_trading(self, num_trades: int = 10, 
                             intervalo_segundos: float = 2.0,
                             usar_consenso: bool = True) -> list:
        """
        Simula uma sessão de trading com múltiplos trades
        
        Args:
            num_trades: Número de trades para simular
            intervalo_segundos: Intervalo entre trades
            usar_consenso: Se deve usar consenso de modelos
        
        Returns:
            Lista com resultados de todos os trades
        """
        print(f"🚀 Iniciando simulação de {num_trades} trades...")
        print(f"⏱️  Intervalo: {intervalo_segundos} segundos")
        print(f"🤝 Usando consenso: {usar_consenso}")
        print("-" * 60)
        
        resultados = []
        
        for i in range(num_trades):
            print(f"\n📊 Trade #{i+1}/{num_trades}")
            
            # Gerar dados simulados
            dados_trade = self.gerar_dados_trade_simulados()
            
            # Processar trade
            resultado = self.processar_trade_tempo_real(dados_trade, usar_consenso)
            
            # Exibir resultado
            if resultado['sucesso']:
                if usar_consenso:
                    predicao = resultado['predicao_consenso']
                    num_modelos = resultado['num_modelos']
                    print(f"🎯 Predição: {predicao:.6f} ({resultado['sinal']})")
                    print(f"📈 Confiança: {resultado['confianca']:.6f}")
                    print(f"🤝 Modelos: {num_modelos} | Desvio: {resultado['desvio_padrao']:.6f}")
                else:
                    predicao = resultado['predicao_individual']
                    modelo = resultado['modelo_usado']
                    print(f"🎯 Predição: {predicao:.6f} ({resultado['sinal']})")
                    print(f"📈 Confiança: {resultado['confianca']:.6f}")
                    print(f"🤖 Modelo: {modelo} | Score: {resultado['score_modelo']:.6f}")
            else:
                print(f"❌ Erro: {resultado['erro']}")
            
            resultados.append(resultado)
            
            # Aguardar antes do próximo trade
            if i < num_trades - 1:
                time.sleep(intervalo_segundos)
        
        # Exibir estatísticas finais
        self._exibir_estatisticas_finais()
        
        return resultados
    
    def _exibir_estatisticas_finais(self):
        """Exibe estatísticas finais da simulação"""
        print("\n" + "=" * 60)
        print("📊 ESTATÍSTICAS FINAIS")
        print("=" * 60)
        print(f"📈 Total de trades: {self.estatisticas['total_trades']}")
        print(f"📈 Predições positivas: {self.estatisticas['predicoes_positivas']}")
        print(f"📉 Predições negativas: {self.estatisticas['predicoes_negativas']}")
        print(f"📊 Predições neutras: {self.estatisticas['total_trades'] - self.estatisticas['predicoes_positivas'] - self.estatisticas['predicoes_negativas']}")
        
        if self.estatisticas['total_trades'] > 0:
            pct_positivas = (self.estatisticas['predicoes_positivas'] / self.estatisticas['total_trades']) * 100
            pct_negativas = (self.estatisticas['predicoes_negativas'] / self.estatisticas['total_trades']) * 100
            print(f"📊 % Positivas: {pct_positivas:.1f}%")
            print(f"📊 % Negativas: {pct_negativas:.1f}%")

def exemplo_uso_avancado():
    """
    Exemplo avançado de uso do gerenciador com diferentes cenários
    """
    print("🔧 Inicializando gerenciador de modelos...")
    gerenciador = GerenciadorModelos()
    
    # Listar modelos disponíveis
    modelos_disponiveis = gerenciador.listar_modelos_disponiveis()
    if not modelos_disponiveis:
        print("❌ Nenhum modelo encontrado!")
        return
    
    print(f"📁 Modelos disponíveis: {len(modelos_disponiveis)} timestamps")
    
    # Carregar diferentes modelos para teste
    print("\n🔧 Carregando modelos...")
    
    # Carregar o melhor modelo de cada timestamp (máximo 3)
    timestamps_ordenados = sorted(modelos_disponiveis.keys(), reverse=True)[:3]
    modelos_carregados = []
    
    for timestamp in timestamps_ordenados:
        nome_modelo = gerenciador.carregar_modelo(timestamp, rank=0)
        if nome_modelo:
            modelos_carregados.append(nome_modelo)
            print(f"✅ Carregado: {nome_modelo}")
    
    if not modelos_carregados:
        print("❌ Nenhum modelo foi carregado!")
        return
    
    # Criar simulador
    simulador = SimuladorTradesTempoReal(gerenciador)
    
    # Exemplo 1: Simulação com consenso
    print("\n" + "=" * 60)
    print("🎯 SIMULAÇÃO 1: Usando consenso de modelos")
    print("=" * 60)
    resultados_consenso = simulador.simular_sessao_trading(
        num_trades=5, 
        intervalo_segundos=1.0,
        usar_consenso=True
    )
    
    # Exemplo 2: Simulação com modelo individual
    print("\n" + "=" * 60)
    print("🎯 SIMULAÇÃO 2: Usando modelo individual")
    print("=" * 60)
    resultados_individual = simulador.simular_sessao_trading(
        num_trades=5, 
        intervalo_segundos=1.0,
        usar_consenso=False
    )
    
    # Exemplo 3: Comparação de métodos de consenso
    print("\n" + "=" * 60)
    print("🎯 COMPARAÇÃO DE MÉTODOS DE CONSENSO")
    print("=" * 60)
    
    dados_trade_teste = simulador.gerar_dados_trade_simulados()
    
    metodos = ['media', 'mediana', 'peso_score']
    for metodo in metodos:
        resultado = gerenciador.predizer_trade_consenso(
            dados_trade_teste, 
            metodo_consenso=metodo
        )
        
        if 'erro' not in resultado:
            print(f"📊 {metodo.upper()}: {resultado['predicao_consenso']:.6f}")
            print(f"   Desvio: {resultado['desvio_padrao']:.6f}")
            print(f"   Modelos: {resultado['num_modelos']}")
        else:
            print(f"❌ {metodo.upper()}: {resultado['erro']}")
    
    # Exemplo 4: Predição com modelo específico
    print("\n" + "=" * 60)
    print("🎯 PREDIÇÃO COM MODELO ESPECÍFICO")
    print("=" * 60)
    
    for nome_modelo in modelos_carregados:
        resultado = gerenciador.predizer_trade(nome_modelo, dados_trade_teste)
        
        if 'erro' not in resultado:
            print(f"🤖 {nome_modelo}: {resultado['predicao_final']:.6f}")
            print(f"   Score: {resultado['score']:.6f}")
            print(f"   Core: {resultado['core_inicial']}")
        else:
            print(f"❌ {nome_modelo}: {resultado['erro']}")

if __name__ == "__main__":
    exemplo_uso_avancado()
