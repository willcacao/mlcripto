# exemplo_integracao_real.py
# Exemplo de integração com dados reais de trades

import json
import pandas as pd
from model_manager import GerenciadorModelos
from uso_producao import PreditorTrades

class IntegradorDadosReais:
    """
    Classe para integrar o sistema de predição com dados reais de trades
    """
    
    def __init__(self, modelos_dir: str = "modelos"):
        self.preditor = PreditorTrades(modelos_dir)
        self.gerenciador = self.preditor.gerenciador
    
    def carregar_dados_trades(self, arquivo_trades: str) -> list:
        """
        Carrega dados de trades de um arquivo JSON
        
        Args:
            arquivo_trades: Caminho para o arquivo de trades
        
        Returns:
            Lista de trades
        """
        try:
            with open(arquivo_trades, 'r') as f:
                dados = json.load(f)
            
            # Extrair trades da estrutura
            if 'data' in dados:
                trades = dados['data']
            else:
                trades = dados
            
            print(f"✅ Carregados {len(trades)} trades do arquivo {arquivo_trades}")
            return trades
            
        except Exception as e:
            print(f"❌ Erro ao carregar dados: {e}")
            return []
    
    def preparar_dados_trade(self, trade: dict) -> dict:
        """
        Prepara dados de um trade para predição
        
        Args:
            trade: Dados brutos do trade
        
        Returns:
            Dados preparados para predição
        """
        # Mapeamento de campos (ajuste conforme sua estrutura de dados)
        mapeamento = {
            'rsi_14': 'rsi_14',
            'rsi_21': 'rsi_21', 
            'macd': 'macd',
            'macd_signal': 'macd_signal',
            'bb_upper': 'bb_upper',
            'bb_lower': 'bb_lower',
            'bb_middle': 'bb_middle',
            'atr_14': 'atr_14',
            'volume': 'volume',
            'price': 'price',
            'stoch_k': 'stoch_k',
            'stoch_d': 'stoch_d',
            'ema_9': 'ema_9',
            'ema_21': 'ema_21',
            'sma_50': 'sma_50',
            'sma_200': 'sma_200'
        }
        
        dados_preparados = {}
        
        for campo_destino, campo_origem in mapeamento.items():
            if campo_origem in trade:
                dados_preparados[campo_destino] = trade[campo_origem]
            else:
                # Valor padrão se o campo não existir
                if 'rsi' in campo_destino:
                    dados_preparados[campo_destino] = 50.0
                elif 'macd' in campo_destino:
                    dados_preparados[campo_destino] = 0.0
                elif 'bb_' in campo_destino:
                    dados_preparados[campo_destino] = 1.0200
                elif campo_destino == 'atr_14':
                    dados_preparados[campo_destino] = 0.0025
                elif campo_destino == 'volume':
                    dados_preparados[campo_destino] = 1000000
                elif campo_destino == 'price':
                    dados_preparados[campo_destino] = 1.0200
                elif 'stoch' in campo_destino:
                    dados_preparados[campo_destino] = 50.0
                elif 'ema' in campo_destino or 'sma' in campo_destino:
                    dados_preparados[campo_destino] = 1.0200
        
        return dados_preparados
    
    def analisar_trade_individual(self, trade: dict, usar_consenso: bool = True) -> dict:
        """
        Analisa um trade individual
        
        Args:
            trade: Dados do trade
            usar_consenso: Se deve usar consenso de modelos
        
        Returns:
            Resultado da análise
        """
        # Preparar dados
        dados_preparados = self.preparar_dados_trade(trade)
        
        # Fazer predição
        resultado = self.preditor.predizer_trade(dados_preparados, usar_consenso)
        
        # Adicionar informações do trade original
        resultado['trade_original'] = trade
        resultado['dados_preparados'] = dados_preparados
        
        return resultado
    
    def analisar_multiplos_trades(self, trades: list, usar_consenso: bool = True, 
                                max_trades: int = None) -> list:
        """
        Analisa múltiplos trades
        
        Args:
            trades: Lista de trades
            usar_consenso: Se deve usar consenso
            max_trades: Número máximo de trades para analisar
        
        Returns:
            Lista com resultados de análise
        """
        if max_trades:
            trades = trades[:max_trades]
        
        print(f"🔍 Analisando {len(trades)} trades...")
        
        resultados = []
        for i, trade in enumerate(trades):
            if i % 100 == 0:
                print(f"📊 Processando trade {i+1}/{len(trades)}")
            
            resultado = self.analisar_trade_individual(trade, usar_consenso)
            resultados.append(resultado)
        
        return resultados
    
    def gerar_relatorio_analise(self, resultados: list) -> dict:
        """
        Gera relatório de análise dos trades
        
        Args:
            resultados: Lista de resultados de análise
        
        Returns:
            Relatório consolidado
        """
        # Filtrar resultados válidos
        resultados_validos = [r for r in resultados if r['sucesso']]
        
        if not resultados_validos:
            return {
                'erro': 'Nenhum resultado válido encontrado'
            }
        
        # Estatísticas gerais
        total_trades = len(resultados)
        trades_validos = len(resultados_validos)
        
        # Análise de sinais
        sinais = [r['sinal'] for r in resultados_validos]
        compras = sinais.count('COMPRA')
        vendas = sinais.count('VENDA')
        neutros = sinais.count('NEUTRO')
        
        # Análise de confiança
        confiancas = [r['confianca'] for r in resultados_validos]
        confianca_media = sum(confiancas) / len(confiancas)
        confianca_max = max(confiancas)
        confianca_min = min(confiancas)
        
        # Análise de predições
        predicoes = [r['predicao'] for r in resultados_validos]
        predicao_media = sum(predicoes) / len(predicoes)
        predicoes_positivas = len([p for p in predicoes if p > 0])
        predicoes_negativas = len([p for p in predicoes if p < 0])
        
        return {
            'resumo_geral': {
                'total_trades': total_trades,
                'trades_validos': trades_validos,
                'taxa_sucesso': (trades_validos / total_trades) * 100 if total_trades > 0 else 0
            },
            'analise_sinais': {
                'compras': compras,
                'vendas': vendas,
                'neutros': neutros,
                'pct_compras': (compras / trades_validos) * 100 if trades_validos > 0 else 0,
                'pct_vendas': (vendas / trades_validos) * 100 if trades_validos > 0 else 0,
                'pct_neutros': (neutros / trades_validos) * 100 if trades_validos > 0 else 0
            },
            'analise_confianca': {
                'media': confianca_media,
                'maxima': confianca_max,
                'minima': confianca_min,
                'desvio_padrao': (sum((c - confianca_media) ** 2 for c in confiancas) / len(confiancas)) ** 0.5
            },
            'analise_predicoes': {
                'media': predicao_media,
                'positivas': predicoes_positivas,
                'negativas': predicoes_negativas,
                'pct_positivas': (predicoes_positivas / trades_validos) * 100 if trades_validos > 0 else 0,
                'pct_negativas': (predicoes_negativas / trades_validos) * 100 if trades_validos > 0 else 0
            },
            'modelos_utilizados': {
                'num_modelos': resultados_validos[0].get('num_modelos', 1) if resultados_validos else 0,
                'metodo': resultados_validos[0].get('metodo', 'N/A') if resultados_validos else 'N/A'
            }
        }
    
    def salvar_resultados(self, resultados: list, arquivo_saida: str):
        """
        Salva resultados em arquivo JSON
        
        Args:
            resultados: Lista de resultados
            arquivo_saida: Caminho do arquivo de saída
        """
        try:
            # Converter para formato serializável
            resultados_serializaveis = []
            for resultado in resultados:
                resultado_serializavel = {
                    'sucesso': resultado['sucesso'],
                    'predicao': resultado.get('predicao', None),
                    'sinal': resultado.get('sinal', None),
                    'confianca': resultado.get('confianca', None),
                    'metodo': resultado.get('metodo', None),
                    'erro': resultado.get('erro', None)
                }
                
                # Adicionar informações adicionais se disponíveis
                if 'num_modelos' in resultado:
                    resultado_serializavel['num_modelos'] = resultado['num_modelos']
                if 'desvio_padrao' in resultado:
                    resultado_serializavel['desvio_padrao'] = resultado['desvio_padrao']
                
                resultados_serializaveis.append(resultado_serializavel)
            
            with open(arquivo_saida, 'w') as f:
                json.dump(resultados_serializaveis, f, indent=2)
            
            print(f"✅ Resultados salvos em {arquivo_saida}")
            
        except Exception as e:
            print(f"❌ Erro ao salvar resultados: {e}")

def exemplo_analise_completa():
    """
    Exemplo completo de análise de dados reais
    """
    print("🔍 EXEMPLO DE ANÁLISE COM DADOS REAIS")
    print("=" * 60)
    
    # Inicializar integrador
    integrador = IntegradorDadosReais()
    
    # Verificar modelos carregados
    print(f"🤖 Modelos carregados: {len(integrador.preditor.modelos_carregados)}")
    for modelo in integrador.preditor.modelos_carregados:
        info = integrador.gerenciador.obter_info_modelo(modelo)
        if info:
            print(f"   - {modelo}: {info['core_inicial']} (Score: {info['score']:.6f})")
    
    # Tentar carregar dados reais
    arquivo_trades = "trades.json"
    
    try:
        trades = integrador.carregar_dados_trades(arquivo_trades)
        
        if not trades:
            print("⚠️  Nenhum trade encontrado, usando dados simulados...")
            # Criar dados simulados para exemplo
            trades = []
            for i in range(10):
                trade_simulado = {
                    'rsi_14': 50 + (i * 3),
                    'rsi_21': 45 + (i * 2),
                    'macd': 0.1 + (i * 0.02),
                    'macd_signal': 0.08 + (i * 0.015),
                    'bb_upper': 1.0250 + (i * 0.001),
                    'bb_lower': 1.0150 - (i * 0.001),
                    'bb_middle': 1.0200,
                    'atr_14': 0.0025,
                    'volume': 1000000 + (i * 100000),
                    'price': 1.0200 + (i * 0.001)
                }
                trades.append(trade_simulado)
        
        # Analisar trades
        print(f"\n📊 Analisando {len(trades)} trades...")
        resultados = integrador.analisar_multiplos_trades(trades, usar_consenso=True, max_trades=50)
        
        # Gerar relatório
        print("\n📋 Gerando relatório...")
        relatorio = integrador.gerar_relatorio_analise(resultados)
        
        # Exibir relatório
        print("\n" + "=" * 60)
        print("📊 RELATÓRIO DE ANÁLISE")
        print("=" * 60)
        
        if 'erro' in relatorio:
            print(f"❌ {relatorio['erro']}")
        else:
            # Resumo geral
            resumo = relatorio['resumo_geral']
            print(f"📈 Total de trades: {resumo['total_trades']}")
            print(f"✅ Trades válidos: {resumo['trades_validos']}")
            print(f"📊 Taxa de sucesso: {resumo['taxa_sucesso']:.1f}%")
            
            # Análise de sinais
            sinais = relatorio['analise_sinais']
            print(f"\n🎯 Análise de Sinais:")
            print(f"   📈 Compras: {sinais['compras']} ({sinais['pct_compras']:.1f}%)")
            print(f"   📉 Vendas: {sinais['vendas']} ({sinais['pct_vendas']:.1f}%)")
            print(f"   ⚖️  Neutros: {sinais['neutros']} ({sinais['pct_neutros']:.1f}%)")
            
            # Análise de confiança
            confianca = relatorio['analise_confianca']
            print(f"\n📊 Análise de Confiança:")
            print(f"   📈 Média: {confianca['media']:.6f}")
            print(f"   📊 Máxima: {confianca['maxima']:.6f}")
            print(f"   📉 Mínima: {confianca['minima']:.6f}")
            print(f"   📏 Desvio: {confianca['desvio_padrao']:.6f}")
            
            # Análise de predições
            predicoes = relatorio['analise_predicoes']
            print(f"\n🎯 Análise de Predições:")
            print(f"   📈 Média: {predicoes['media']:.6f}")
            print(f"   📊 Positivas: {predicoes['positivas']} ({predicoes['pct_positivas']:.1f}%)")
            print(f"   📉 Negativas: {predicoes['negativas']} ({predicoes['pct_negativas']:.1f}%)")
            
            # Modelos utilizados
            modelos = relatorio['modelos_utilizados']
            print(f"\n🤖 Modelos Utilizados:")
            print(f"   📊 Número: {modelos['num_modelos']}")
            print(f"   🔧 Método: {modelos['metodo']}")
        
        # Salvar resultados
        arquivo_saida = "resultados_analise.json"
        integrador.salvar_resultados(resultados, arquivo_saida)
        
        # Exibir alguns exemplos
        print(f"\n📋 Exemplos de Resultados:")
        for i, resultado in enumerate(resultados[:3]):
            if resultado['sucesso']:
                print(f"   Trade {i+1}: {resultado['sinal']} (Confiança: {resultado['confianca']:.6f})")
            else:
                print(f"   Trade {i+1}: Erro - {resultado['erro']}")
        
    except Exception as e:
        print(f"❌ Erro na análise: {e}")

if __name__ == "__main__":
    exemplo_analise_completa()
