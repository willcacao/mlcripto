# Ajuste os imports conforme a estrutura do seu projeto
from backtest.run_strategies import run_strategies
from backtest.strategy_config import STRATEGY_CONFIG
from load_data import load_data
import json

# ===========================
# Carregamento das estratégias
# ===========================

json_file = "trades0.json"
PROPORCAO_TESTE = 0.001
timestamp = ""
tipo = 0
LINHA_CORTE_CORE = 120 # 120
LINHA_CORTE_INDEX = 100 # 80

def montar_estrategias_csv2(timestamp, num_indice=20, num_estrategias=50, tipo=0):
    import csv
    num_csv = int(tipo) - 1

    # Carrega o arquivo CSV correspondente ao timestamp informado
    csv_index = f"modelos/{timestamp}/_estrategias_resultados1.csv"
    csv_core = f"modelos/{timestamp}/_estrategias_resultados{num_csv}.csv"
    estrategias_dinamicas = {}
    corte_min = 0
    numero_maximo_pares = 3
    saldo_inicial = 1000
    taxa_padrao = 0.001


    linhas_index = []
    try:
        with open(csv_index, "r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                linhas_index.append(row)
    except Exception as e:
        print(f"❌ Erro ao carregar o CSV de estratégias: {e}")

    linhas_core = []
    try:
        with open(csv_core, "r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            # reader = sorted(csv.DictReader(csvfile), key=lambda row: int(row.get("total_operacoes", 0)))
            
            for row in reader:
                rent = float(row.get("rentabilidade", 0) or 0)
                win_rate = float(row.get("win_rate", 0) or 0)
                expectancy = float(row.get("expectancy", 0) or 0)
                if num_csv == 1:
                    linhas_core.append(row)
                else:
                    if rent > 0 and win_rate >= 60:
                        if expectancy < 5:
                            linhas_core.append(row)
                    elif rent > 0 and (win_rate >= 40 and win_rate < 60):
                        linhas_core.append(row)
    except Exception as e:
        print(f"❌ Erro ao carregar o CSV de estratégias: {e}")

    print("Estratégias Core: ", len(linhas_core))
    print("Estratégias Index: ", len(linhas_index))

    for row in linhas_core[:LINHA_CORTE_CORE]:
        core_raw = row.get("strategy_id", "")
        for csv in linhas_index[:LINHA_CORTE_INDEX]:
            indice = csv.get("strategy_id", "")
            nome_concatenado = f"{core_raw}_{indice}"
            core = nome_concatenado.split('_')
            # print(core)

            # Verifica se o array core já possui o item indice
            # if indice in core:
            #     continue
            if num_csv == 1:
                if indice == core_raw:
                    continue
            else:
                # if indice in core:
                #     continue
                # Verifica se já existe uma estratégia com os mesmos cores (independente da ordem)
                ja_existe = False
                set_core = set(core)
                for estrategia_existente in estrategias_dinamicas.values():
                    model_path_existente = estrategia_existente.get("parametros", {}).get("model_path", [])
                    if set(model_path_existente) == set_core:
                        ja_existe = True
                        break
                if ja_existe:
                    continue

            estrategias_dinamicas[nome_concatenado] = {
                "on": True,
                "config": {
                    "numeroMaximoPares": numero_maximo_pares,
                    "saldoInicial": saldo_inicial,
                    "taxaPadrao": taxa_padrao
                },
                "parametros": {
                    "corte": { "min": corte_min },
                    "model_path": core,
                    "timestamp": timestamp
                }
            }

    return estrategias_dinamicas

def montar_estrategias_csv(timestamp, num_indice=LINHA_CORTE_CORE, num_estrategias=LINHA_CORTE_INDEX, tipo=0):
    import csv
    num_csv = int(tipo) - 1

    # Carrega o arquivo CSV correspondente ao timestamp informado
    csv_filename = f"modelos/{timestamp}/_estrategias_resultados{num_csv}.csv"
    estrategias_dinamicas = {}
    corte_min = 0
    numero_maximo_pares = 3
    saldo_inicial = 1000
    taxa_padrao = 0.001


    linhas_csv = []
    try:
        with open(csv_filename, "r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                linhas_csv.append(row)
    except Exception as e:
        print(f"❌ Erro ao carregar o CSV de estratégias: {e}")

    topx = []
    for row in linhas_csv[:num_indice]:
        topx.append(row)
        # estrategias_dinamicas[row.get("strategy_id", "")] = {
        #         "on": True,
        #         "config": {
        #             "numeroMaximoPares": numero_maximo_pares,
        #             "saldoInicial": saldo_inicial,
        #             "taxaPadrao": taxa_padrao
        #         },
        #         "parametros": {
        #             "corte": { "min": corte_min },
        #             "model_path": row.get("strategy_id", ""),
        #             "timestamp": timestamp
        #         }
        #     }

    for row in topx:
        indice = row.get("strategy_id", "")
        for csv in linhas_csv[:num_estrategias]:
            estrategia = csv.get("strategy_id", "")
            if indice != estrategia:
                nome_concatenado = f"{indice}_{estrategia}"
            else:
                nome_concatenado = f"{indice}"
            # print(indice, estrategia)
            # nome_concatenado = f"{indice}_{estrategia}"
            core = nome_concatenado.split('_')
            # Verifica se já existe uma estratégia com os mesmos cores (independente da ordem)
            ja_existe = False
            set_core = set(core)
            for estrategia_existente in estrategias_dinamicas.values():
                model_path_existente = estrategia_existente.get("parametros", {}).get("model_path", [])
                if set(model_path_existente) == set_core:
                    ja_existe = True
                    break
            if ja_existe:
                continue
            estrategias_dinamicas[nome_concatenado] = {
                "on": True,
                "config": {
                    "numeroMaximoPares": numero_maximo_pares,
                    "saldoInicial": saldo_inicial,
                    "taxaPadrao": taxa_padrao
                },
                "parametros": {
                    "corte": { "min": corte_min },
                    "model_path": core,
                    "timestamp": timestamp
                }
            }

    return estrategias_dinamicas

def montar_estrategias(timestamp):
    with open(f"modelos/{timestamp}/_resumo_modelos.json", "r") as f:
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

def strategy_runner(timestamp="17_08_25-15-50", tipo="1",trades=None,config_overrides=None):

    # Aplicar overrides se fornecidos
    if config_overrides:
        for key, value in config_overrides.items():
            if key in globals():
                globals()[key] = value
            else:
                print(f"⚠️ Variável '{key}' não encontrada nas configurações globais")
        
        # Recalcular dependências
        if 'FEE_BPS' in config_overrides or 'SLIP_BPS' in config_overrides:
            globals()['NET_BPS'] = (globals()['FEE_BPS'] + globals()['SLIP_BPS']) / 1e4
        
        if 'SEED' in config_overrides:
            globals()['XGB_PARAMS']['seed'] = globals()['SEED']

    print("\n" + "🔸"*30)
    print(f"🟠 Executando estratégia {tipo} do modelo {timestamp} 🟠") 
    print("🔸"*30 + "")

    # ===========================
    # Carregamento dos dados (apenas 15% finais para teste)
    # ===========================
    if trades is None:  
        with open(json_file, "r") as f:
            trades_raw = json.load(f)
            all_trades = trades_raw.get("data", [])
    else:
        all_trades = trades
        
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
    config = {
        "file": True
    }
    # ===========================
    # Execução das estratégias
    # ===========================
    if tipo == 0:
        # print(f"🟠 Configuração das estratégias: {strategies_config}")
        resultados = run_strategies(trades, strategies_config, timestamp, tipo, config)
    elif tipo == 6:
        resultados = run_strategies(trades, strategies_config, timestamp, tipo, config)
    elif tipo == 1:
        # print(f"🟠 Tipo index: {tipo}")
        strategies = montar_estrategias(timestamp)
        resultados = run_strategies(trades, strategies, timestamp, tipo, config)
    else:
        retorno = montar_estrategias_csv(timestamp, tipo=tipo)
        if len(retorno) > 0:
            print("Estratégias carregadas: ", len(retorno))
            # print(f"🟠 Tipo index: {retorno}")
            resultados = run_strategies(trades, retorno, timestamp, tipo, config)
        else:
            print("Nenhuma estratégia carregada")
            return

    # print(f"\n📋 Resultados retornados: {len(resultados)} estratégias processadas")
    # print(f"🟠 Resultados: {resultados['resumos']}")

    return resultados
    # retorno = montar_estrategias_csv(timestamp)
    # print(retorno)

if __name__ == "__main__":
    dados_json_treino, dados_json_teste = load_data(None, None, 1735689600000, 1751241600000, "trades5-3.json")
    print("Trades len: ", len(dados_json_teste))
    strategy_runner(timestamp=timestamp , tipo=tipo, trades=dados_json_teste)