from typing import Dict, Any, List
from .strategy import Strategy
from .strategy_config import STRATEGY_CONFIG
import json

from datetime import datetime

class StrategyManager:
    """
    Gerencia múltiplas estratégias simultaneamente
    """
    
    def __init__(self, strategies_config: Dict[str, Any] = None, dir_model: str = None, tipo: int = None, config: dict = None):
        self.strategies_config = strategies_config or STRATEGY_CONFIG
        self.strategies: Dict[str, Strategy] = {}
        self.active_strategies: List[Strategy] = []
        self.dir_model = dir_model
        self.tipo = tipo
        self.config = config
        self.load_strategies()

        print("🟠 Configuração do gerenciador de estratégias: ", self.config)
    
    def load_strategies(self) -> None:
        """
        Carrega as estratégias da configuração fornecida
        """
        try:
            config = self.strategies_config
            
            for strategy_id, strategy_config in config.items():
                if strategy_config.get("on", False):
                    strategy = Strategy(strategy_id, strategy_config, self.dir_model, self.tipo, self.config)
                    self.strategies[strategy_id] = strategy
                    self.active_strategies.append(strategy)
                    # print(f"✅ Estratégia carregada: {strategy_id}")
                # else:
                    # print(f"⏸️  Estratégia desabilitada: {strategy_id}")
            
            print(f"\n📊 Total de estratégias ativas: {len(self.active_strategies)}")
            
        except Exception as e:
            print(f"❌ Erro ao carregar estratégias: {e}")
    
    def process_trade(self, trade: Dict[str, Any]) -> Dict[str, bool]:
        """
        Processa um trade em todas as estratégias ativas
        Retorna um dicionário com o resultado de cada estratégia
        """
        results = {}
        
        for strategy in self.active_strategies:
            executed = strategy.execute_trade(trade)
            results[strategy.id] = executed
            
            # if executed:
                # print(f"🎯 Trade executado na estratégia: {strategy.id}")
        
        return results
    
    def finalize_all(self, metricas_adicionais) -> Dict[str, Any]:
        """
        Finaliza todas as estratégias e retorna os resultados
        """
        print("\n🏁 Finalizando todas as estratégias...")
        
        results = {}
        summaries = {}
        
        for strategy in self.active_strategies:
            # print(f"📊 Calculando métricas para: {strategy.id}")
            result = strategy.finalize()
            summary = strategy.get_summary(metricas_adicionais)
            
            results[strategy.id] = result
            summaries[strategy.id] = summary
        
        # Ordena por rentabilidade
        sorted_summaries = dict(sorted(
            summaries.items(), 
            key=lambda x: x[1].get("rentabilidade", 0), 
            reverse=True
        ))
        
        return {
            "resultados_completos": results,
            "resumos": summaries,
            "ranking_por_rentabilidade": sorted_summaries
        }
    
    def get_active_strategies(self) -> List[Strategy]:
        """
        Retorna lista de estratégias ativas
        """
        return self.active_strategies
    
    def get_strategy_by_id(self, strategy_id: str) -> Strategy:
        """
        Retorna uma estratégia específica por ID
        """
        return self.strategies.get(strategy_id)
    
    def print_summary(self, results: Dict[str, Any]) -> None:
        """
        Imprime um resumo dos resultados
        """
        print("\n" + "="*80)
        print("📊 RESUMO DOS RESULTADOS")
        print("="*80)
        
        ranking = results.get("ranking_por_rentabilidade", {})
        
        for i, (strategy_id, summary) in enumerate(ranking.items(), 1):
            if i == 5:
                print(f"\n🏆 #{i} - {strategy_id.upper()}")
                print(f"   💰 Saldo Final: ${summary.get('saldo_final', 0):.2f}")
                print(f"   📈 Rentabilidade: {summary.get('rentabilidade', 0):.2f}%")
                print(f"   🎯 Win Rate: {summary.get('win_rate', 0):.1f}%")
                print(f"   📊 Total Operações: {summary.get('total_operacoes', 0)}")
                print(f"   💵 Lucro Total: ${summary.get('lucro_total', 0):.2f}")
                print(f"   📉 Perda Total: ${summary.get('perda_total', 0):.2f}")
                print(f"   ⚡ Expectancy: {summary.get('expectancy', 0):.2f}")
                print(f"   🔥 Profit Factor: {summary.get('profit_factor', 0):.2f}")
                print(f"   🔥 Operações: {summary.get('total_operacoes', 0)}")
                print(f"   🔥 Com Lucro: {summary.get('operacoes_com_lucro', 0)}")
                print(f"   🔥 Com Prejuizo: {summary.get('operacoes_com_prejuizo', 0)}")
                print(f"   🔥 RMSE XGB: {summary.get('rmse', 0):.2f}")
                print(f"   🔥 Total de Execuções: {summary.get('trades', 0)}")
                print(f"   🔥 Acertos: {summary.get('acertos', 0)}")
                print(f"   🔥 Erros: {summary.get('erros', 0)}")
                print(f"   🔥 Taxa de Acerto: {summary.get('taxa_acerto', 0)}")
                print(f"   🔥 Lucro Total: ${summary.get('lucro_total', 0):.2f}")
                print(f"   🔥 Perda Total: ${summary.get('perda_total', 0):.2f}")
        print("\n" + "="*80)

    def save_results(self, results: Dict[str, Any], filename: str = "estrategias_resultados1.json") -> None:
        """
        Salva os resultados em um arquivo JSON
        """
        salvar = self.config.get("file")
        if salvar == False:
            print("🟠 Não salvar resultados em arquivo JSON", self.config.get("file"))
            return

        timestamp = datetime.now().strftime("%d_%m_%y-%H-%M")
        dirname = "modelos/" + self.dir_model

        if self.tipo == 0:
            # dirname = "relatorios"
            # csv_filename = dirname + "/" + timestamp + ".csv"
            csv_filename = dirname + "/_relatorio_final.csv"

        else:
            csv_filename = dirname + "/_" + "estrategias_resultados" + str(self.tipo) + ".csv"

        try:
            # salva o resultado completo em json
            # with open(filename, 'w', encoding='utf-8') as f:
            #     json.dump(results, f, indent=2, ensure_ascii=False, default=numpy_serializer)

            # Salva o resumo das estratégias em CSV, se existir
            import csv

            resumos = results.get("resumos")
            if resumos and isinstance(resumos, dict) and len(resumos) > 0:
                # Converte dicionário para lista de dicionários
                resumos_lista = []
                for strategy_id, summary in resumos.items():
                    summary_copy = summary.copy()
                    summary_copy['strategy_id'] = strategy_id  # Adiciona ID da estratégia
                    resumos_lista.append(summary_copy)
                
                # Descobre os campos do primeiro dicionário
                campos = list(resumos_lista[0].keys())
                
                try:
                    # Ordena a lista de resumos por 'lucro_total' do maior para o menor antes de salvar
                    resumos_lista_ordenada = sorted(resumos_lista, key=lambda x: x.get('rentabilidade', 0), reverse=True)
                    with open(csv_filename, "w", encoding="utf-8", newline="") as csvfile:
                        writer = csv.DictWriter(csvfile, fieldnames=campos)
                        writer.writeheader()
                        for linha in resumos_lista_ordenada:
                            writer.writerow(linha)

                    print(f"💾 Resumo das estratégias salvo em: {csv_filename}")
                except Exception as e:
                    print(f"❌ Erro ao salvar CSV de resumos: {e}")

            print(f"💾 Resultados salvos em: {filename}")
        except Exception as e:
            print(f"❌ Erro ao salvar resultados: {e}")


def numpy_serializer(obj):
    """Função auxiliar para serializar tipos numpy"""
    import numpy as np
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
