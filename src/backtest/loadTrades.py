# Ajuste os imports conforme a estrutura do seu projeto
from run_strategies import run_strategies
from strategy_config import STRATEGY_CONFIG
import json

# ===========================
# Carregamento das estratégias
# ===========================
import os

os.environ["TIPO"] = "1"

PROPORCAO_TESTE = 0.7

def montar_estrategias(timestamp):
    with open(f"../modelos/{timestamp}/_resumo_modelos.json", "r") as f:
        resumo_raw = json.load(f)
        resumo = resumo_raw.get("modelos", [])
        config = resumo_raw.get("configuracoes", {})

    print("Configurações do XGB: ")
    print(json.dumps(config, indent=4, ensure_ascii=False))
    print("\n")

    # Monta um dicionário dinâmico de estratégias a partir dos itens do resumo
    estrategias_dinamicas = {}

    for item in resumo:
        # Exemplo: extrair parâmetros do item do resumo
        # Supondo que cada item tenha campos como 'nome', 'corte_min', etc.
        nome_estrategia = item.get("core_inicial", "estrategia_dinamica")
        corte_min = item.get("corte_min", 0)
        numero_maximo_pares = item.get("numeroMaximoPares", 3)
        saldo_inicial = item.get("saldoInicial", 1000)
        taxa_padrao = item.get("taxaPadrao", 0.001)
        model_path = item.get("model_path", "")

        estrategias_dinamicas[nome_estrategia] = {
                "on": True,
                "config": {
                    "numeroMaximoPares": numero_maximo_pares,
                    "saldoInicial": saldo_inicial,
                    "taxaPadrao": taxa_padrao
                },
                "parametros": {
                    "corte": { "min": corte_min },
                    "model_path": model_path
                }
            }

    return estrategias_dinamicas


def main(timestamp="17_08_25-15-50"):
    # ===========================
    # Carregamento dos dados (apenas 15% finais para teste)
    # ===========================
    with open("../trades.json", "r") as f:
        trades_raw = json.load(f)
        all_trades = trades_raw.get("data", [])
        
        # Pegar apenas os 15% finais (teste)
        total_trades = len(all_trades)
        test_start = int(total_trades * PROPORCAO_TESTE)  # 85% para treino, 15% para teste
        trades = all_trades[test_start:]
        print(f"Proporção de teste: {PROPORCAO_TESTE}")
        print(f"Total de trades: {total_trades}")
        print(f"Treinamento: {test_start}")
        print(f"Trades para teste: {len(trades)}")

    # Verifique se os dados foram carregados corretamente
    print(f"Total de trades carregados: {len(trades)}")

    # ===========================
    # Carregamento da configuração das estratégias
    # ===========================
    strategies_config = STRATEGY_CONFIG
    print(f"Configuração carregada: {len(strategies_config)} estratégias definidas")

    # ===========================
    # Execução das estratégias
    # ===========================
    if os.environ["TIPO"] == "1":
        # print(strategies)
        strategies = montar_estrategias(timestamp)
        resultados = run_strategies(trades, strategies)
    else:
        resultados = run_strategies(trades, strategies_config)

    print(f"\n📋 Resultados retornados: {len(resultados)} estratégias processadas")

if __name__ == "__main__":
    main(timestamp="18_08_25-12-28")