# from SanitizerService import SanitizerConfig, OutlierRule, DataSanitizer
# from SanitizerCurator import CuratorConfig, Stage1Config, Stage2Config, DatasetCurator
from SanitizerConfig2 import sanitizer, curator
from coreFinderService import run_core_finder
# from coreFinderServiceLightgbm import run_core_finder
from windowsService import salvar_resultados
import json

from app_utils import get_data
import pandas as pd
import numpy as np

def analisar_correlacao(df: pd.DataFrame, features: list, limiar=0.85):
    """
    Mostra pares de indicadores com alta correlação (|r| >= limiar)
    """
    corr = df[features].corr()
    pares = []
    for i in range(len(features)):
        for j in range(i+1, len(features)):
            r = corr.iloc[i, j]
            if abs(r) >= limiar:
                pares.append((features[i], features[j], round(r, 3)))
    df_corr = pd.DataFrame(pares, columns=["feature_1", "feature_2", "corr"])
    df_corr = df_corr.sort_values("corr", ascending=False)
    return df_corr

# dados_pd = pd.DataFrame(dados)

# # Extrair as features do campo 'entrada' e criar um DataFrame
# entrada_features = pd.DataFrame(dados_pd["entrada"].tolist())

# features = ['estocasticoK6c', 'mm50_1c', 'force15m9', 'force30m9', 'signal1c', 'histograma1c', 'volume1c', 'rsi_dist_peso_adx', 'volume6c', 'mm20_1c']

# # Verificar quais features existem no DataFrame de entrada
# features_existentes = [f for f in features if f in entrada_features.columns]
# df_corr = analisar_correlacao(entrada_features, features_existentes, limiar=0.85)
# print(df_corr)


def unificar(*dados_lists):
    """
    Unifica múltiplas listas de dicionários mantendo apenas uma linha por timestamp.
    
    Args:
        *dados_lists: Listas de dicionários com formato {timestamp, symbol, entrada}
        
    Returns:
        list: Lista unificada com timestamps únicos, ordenada por timestamp
    """
    resultado_dict = {}
    
    for dados_list in dados_lists:
        if isinstance(dados_list, list):
            for item in dados_list:
                if isinstance(item, dict) and 'timestamp' in item:
                    timestamp = item['timestamp']
                    # Se o timestamp já existe, mantém o primeiro (ou pode escolher outra lógica)
                    if timestamp not in resultado_dict:
                        resultado_dict[timestamp] = item
                    # Se quiser sobrescrever com o último, descomente a linha abaixo:
                    # resultado_dict[timestamp] = item
    
    # Converter de volta para lista e ordenar por timestamp
    resultado_lista = list(resultado_dict.values())
    return sorted(resultado_lista, key=lambda x: x['timestamp'])

def contagem(dados,show=True,print_title="Total antes do tratamento"):
    positivos = sum(1 for d in dados if d.get("porcentagemVariacao", 0) > 0)
    negativos = sum(1 for d in dados if d.get("porcentagemVariacao", 0) < 0)
    neutros = sum(1 for d in dados if d.get("porcentagemVariacao", 0) == 0)

    if show:
        print(f"🔴 {print_title}: {len(dados)}")
        print(f"🟢 Positivos : {positivos}")
        print(f"🔴 Negativos : {negativos}")
        print(f"🟡 Neutros : {neutros}")

    return positivos, negativos, neutros


if __name__ == "__main__":

    treino_inicio = "2024-01-01"
    treino_fim = "2024-05-30"
    teste_inicio = "2024-06-01"
    teste_fim = "2024-06-30"
    refresh = False

    dados = get_data( treino_inicio, treino_fim, tipo="treino", refresh=refresh)
    dados_teste = get_data( teste_inicio, teste_fim, tipo="teste", refresh=refresh)

    # # Definir as porcentagens para cada parte
    # porcentagens = [40, 40, 20] # 30, 30, 40 # 20, 30, 50 # 50, 30, 20

    # wins = [d for d in dados if d.get("porcentagemVariacao", 0) > 0]
    # loses = [d for d in dados if d.get("porcentagemVariacao", 0) < 0]
    # zeros = [d for d in dados if d.get("porcentagemVariacao", 0) == 0]

    # # # Garantir que a soma das porcentagens é 100
    # # assert sum(porcentagens) == 100, "A soma das porcentagens deve ser 100"

    # # Calcular índices de corte
    # n = len(dados)
    # indices = [round(p * n / 100) for p in porcentagens]

    # # Ajustar índices para garantir que somem n (pode haver arredondamento)
    # while sum(indices) > n:
    #     for i in range(len(indices)):
    #         if indices[i] > 0 and sum(indices) > n:
    #             indices[i] -= 1
    # while sum(indices) < n:
    #     indices[-1] += n - sum(indices)

    # # Dividir os dados
    # p1 = dados[:indices[0]]
    # p2 = dados[indices[0]:indices[0]+indices[1]]
    # p3 = dados[indices[0]+indices[1]:]

    positivos, negativos, neutros = contagem(dados,show=True,print_title="Total antes do tratamento")

    pos , neg , zero = 200 , 4 , 1

    # pos , neg , zero =115 , 30 , 6

    # # dados1 = curator(dados=p2,sub=7,pos=pos,neg=neg,zero=zero)
    # # dados1 = curator(dados=p2,sub=6,pos=pos,neg=neg,zero=zero)
    # wins = curator(dados=wins,sub=5,pos=pos,neg=neg,zero=zero)
    pos , neg , zero = 0 , 150 , 0

    # # loses = curator(dados=loses,sub=5,pos=pos,neg=neg,zero=zero)
    # # loses = curator(dados=loses,sub=4,pos=pos,neg=neg,zero=zero)
    # # loses = curator(dados=loses,sub=3,pos=pos,neg=neg,zero=zero)
    # loses = curator(dados=loses,sub=6,pos=pos,neg=neg,zero=zero)
    # loses = curator(dados=loses,sub=6,pos=pos,neg=neg,zero=zero)
    # loses = curator(dados=loses,sub=6,pos=pos,neg=neg,zero=zero)

    pos , neg , zero = 0 , 0 , 2

    # zeros = curator(dados=zeros,sub=5,pos=pos,neg=neg,zero=zero)


    pos , neg , zero =115 , 30 , 6
    # pos , neg , zero =90 , 30 , 6


    # dados = curator(dados=dados,sub=7,pos=pos,neg=neg,zero=zero)

    # Defina o número de repetições desejado
    num_repeticoes = 3

    for _ in range(num_repeticoes):
        # repet = (num_repeticoes - 1) - _
        dados = curator(dados=dados,sub=7,pos=pos,neg=neg,zero=zero)
        dados = curator(dados=dados,sub=6,pos=pos,neg=neg,zero=zero)
        dados = curator(dados=dados,sub=4,pos=pos,neg=neg,zero=zero)
        dados = curator(dados=dados,sub=3,pos=pos,neg=neg,zero=zero)
        dados = curator(dados=dados,sub=2,pos=pos,neg=neg,zero=zero)
        # dados = curator(dados=dados,sub=1,pos=pos,neg=neg,zero=zero)
        # dados = curator(dados=dados,sub=0,pos=pos,neg=neg,zero=zero)



    # dados = wins + loses + zeros
    # # Conta o número de trades positivos em dados_curados
    # positivos, negativos, neutros = contagem(dados_raw,show=True,print_title="Total pós tratamento 1")

    # ratio_neg = positivos / negativos
    # print(f"🔴 Proporção de negativos : {ratio_neg}")

    # if ratio_neg < ratio_min:
    #     new_neg = round(neg * ratio_neg / ratio)
    #     # new_pos = neg * ratio / ratio_pos
    #     print(f"🔴 Novo neg : {new_neg}")
    #     dados = curator(dados=dados,neg=new_neg)
    # else:
    #     dados = dados_raw

    positivos, negativos, neutros = contagem(dados,show=True,print_title="Total pós tratamento 2")
    ratio_pos = positivos / negativos
    print(f"🔴 Proporção de positivos : {ratio_pos}")

    # 🔶 2) Sanitizer
    dados = sanitizer(dados)


    # 3) Juntar tudo de novo (wins SEM curadoria + curados)
    # dados_finais = wins + dados_curados

    # print(f"🔴 Final: {len(dados_finais)} (Wins intactos: {len(wins)}, Curados: {len(dados_curados)})")


    config = {
        'MODO': "reg",
        'TEST_ALL_TOGETHER': True
    }
    name_modelo = "SanitizerCall3"
    name_dir = "SanitizerCall3"

    # model_dir = run_core_finder(config,dados_sanitizados)

    model_return = run_core_finder(config,dados)

    # print('model_return --> ', model_return)

    # model_dir = run_core_finder(config,dados_finais)
    # model_dir = run_core_finder(config,dados)
    # model_dir = "03_10_25-23-42";

    # from featuresServices import getStartFeatures, getCuratorFeatures
    # print("--------------------------------")
    # print("Features")
    # print("--------------------------------")
    # # result = getStartFeatures(dados_curados,name_modelo,name_dir,"cls")
    # result = getCuratorFeatures(dados_curados,name_modelo,name_dir,"cls")
    # print("--------------------------------")
    # print(result)
    # print("--------------------------------")


    if 1 == 1:

        STRATEGY_CONFIG = {
            "estrategia1": {
                "on": True,
                "config": {
                    "numeroMaximoPares": 3,
                    "saldoInicial": 1000,
                    "taxaPadrao": 0.001,
                },
                "parametros": {
                    "corte": { "min": 0 },
                    "json": "trades0_b.json",
                    "data": {
                        "inicio": 0,
                        "fim": 0
                    }

                }
            }
        }

        RUNNER_CONFIG = {
            "STRATEGY_CONFIG": STRATEGY_CONFIG,
            "PROPORCAO_TESTE": 0.001,
            # "tipo":6
        }
        #     dados_json_teste = dados_json_treino + dados_json_teste
        from strategy_backtest_runner import strategy_runner
        # print(f"🟠 model_dir")
        resultados = strategy_runner(model_return['model_timestamp'],0,dados_teste,RUNNER_CONFIG)
        # resultados = strategy_runner(timestamp,0,dados_combinados,RUNNER_CONFIG)
        # print(f"🟠 Resultados Finais: {resultados}")

        # print(f"Positivos : {num_trades_positivos_dados} de {num_trades_positivos_dados}")
        # print(f"Negativos : {num_trades_negativos_dados} de {num_trades_negativos_dados}")
        # print(f"Neutros : {num_trades_neutros_dados} de {num_trades_neutros_dados}")

        # salvar_resultados(resultados['resumos'], model_dir, None)
        # # print(f"Dados de treino: {dados_json_treino[0]}")
        # # print(f"Dados de teste: {dados_json_teste[0]}")

        # ULTIMO_SALDO = resultados['resumos']['estrategia1']['saldo_final']

