from operator import rshift
from .preditor_xgb import predizer
from typing import Dict, Any, Tuple
import sys
import os
from .node import verifica_entrada
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from getSomeTrades import filter_similar_trades
from load_data import load_data
from filtrar_cores import rank_strategies_from_dict
import numpy as np

import os
import csv

linhas_csv = []
linhas_csv2 = []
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

        }
    }
}
ULTIMO_SALDO = 1000
RUNNER_CONFIG = {
    "STRATEGY_CONFIG": STRATEGY_CONFIG,
    "PROPORCAO_TESTE": 0.7
}


def filtrar_linhas(filtros, campo_retorno):
    """
    linhas_csv: lista de dicionários (cada linha do CSV já carregada como dict)
    filtros: dict no formato:
        {
            "campo1": {"min": 10, "max": 50},
            "campo2": {"min": 5},
            "campo3": {"max": 100}
        }
    campo_retorno: string com o nome do campo que será retornado
    """
    resultados = []
    
    for linha in linhas_csv:
        atende = True
        for campo, cond in filtros.items():
            if campo not in linha:
                atende = False
                break
            
            valor = float(linha[campo])  # converte para número
            if "min" in cond and valor < cond["min"]:
                atende = False
                break
            if "max" in cond and valor > cond["max"]:
                atende = False
                break
        
        if atende and campo_retorno in linha:
            resultados.append(linha[campo_retorno])
    
    return resultados

def carregar_csv(timestamp, tipo):
    if len(linhas_csv) > 0:
        return
    # Carrega o arquivo CSV correspondente ao timestamp informado
    csv_filename = f"modelos/{timestamp}/_estrategias_resultados{tipo}.csv"

    try:
        with open(csv_filename, "r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                linhas_csv.append(row)
    except Exception as e:
        print(f"❌ Erro ao carregar o CSV de estratégias: {e}")

def carregar_csv2(csv_filename,timestamp, tipo):
    if len(linhas_csv2) > 0:
        return
    # Carrega o arquivo CSV correspondente ao timestamp informado
    # csv_filename = f"modelos/{timestamp}/_estrategias_resultados{tipo}.csv"

    try:
        with open(csv_filename, "r", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                linhas_csv2.append(row)
    except Exception as e:
        print(f"❌ Erro ao carregar o CSV2 de estratégias: {e}")

def verificar_predicao(trade: dict, model_path: str) -> float:
    # print(f"🟠 Verificando predição para: {model_path}")
    entrada = trade.get("entrada", {})
    cache = trade.setdefault("_xgb_cache", {})
    if model_path in cache:
        return cache[model_path]
    resultado = predizer(entrada, model_path)
    cache[model_path] = resultado
    return resultado

def salvar_predicao(trade: dict, predicao: float) -> float:
    cache = trade.setdefault("_predicao", predicao)

def validate_strategy(trade: Dict[str, Any], parametros: Dict[str, Any], dir_model: str, tipo: int) -> Tuple[bool, str]:

    icone = "✅" if(trade["porcentagemVariacao"] > 0) else "❌"
    # print(f"🟠 Symbol: {trade['symbol']}, timestamp: {trade['entrada']['timestamp']}, ")
    # if(trade['entrada']['lat10'] >= 2 or trade['entrada']['lat15'] >= 3):
    #     return False, "Estratégia não atendida"
    # if(trade['entrada']['emAlta'] != 1 and trade['entrada']['emAltaBtc'] != 1):
    #     return False, "Estratégia não atendida"
    # entrada = trade.get("entrada", {})
    variacao = trade.get("porcentagemVariacao", 2)

    # 🔻 padrão para core por rentabilidade
    if 1==2:
        if variacao > 1:
            return True, "Estratégia atendida"
    elif tipo == 20:
        verifica_xgb = 0
        try:
            carregar_csv(dir_model, 1) # <----- mudar aqui
            filtros = {
                "rentabilidade": {"min": 0}, # 5% / 0%
                # "win_rate": {"min": 50}, # 60%
                # "expectancy": {"min": 5} # 5%
            }

            resultados = filtrar_linhas(filtros, "strategy_id")
            # print(resultados)
            i = 0
            confirma = 0
            for resultado in resultados:
                # print("resultado: ", resultado)
                core_lista = resultado.split('_')
                # print(len(core_lista), core_lista)
                count = 0
                for core in core_lista:
                    verifica_xgb = verificar_predicao(trade, "modelos/" + dir_model + "/" + core + ".json")
                    # print(len(core_lista), core, verifica_xgb)
                    if verifica_xgb > parametros['corte']['min']:
                        count += 1
                confirma += verifica_xgb
                # if count == len(core_lista):
                #     confirma += 1
                    # return True, "Estratégia atendida"
                if i == 0:
                    break
                i += 1
            # print("confirma: ", confirma)
            if confirma >= 0:
                return True, "Estratégia atendida"

            return False, "Estratégia não atendida"
        finally:
            salvar_predicao(trade, verifica_xgb)
    # 🔺
    elif tipo == 10:
        verifica_xgb = 0
        try:

            # print(f"🟠 Json inicio: {parametros['data']['inicio']}")
            # print(f"🟠 Json fim: {parametros['data']['fim']}")

            # 🟠 Carregar dados de teste
            dados_json_treino, dados_json_teste = load_data(
                None, None, 
                parametros['data']['inicio'], parametros['data']['fim'],
                parametros['json'],
            )
            features = ['adx30mBtc', 'emAlta15mBtc','force15m9Btc', 'lat15', 'atr', 'rsi', 'emAlta15m']
            # 🟠 Filtrar dados de teste
            trades_raio = filter_similar_trades(
                trades_data=dados_json_teste,
                query_trade=trade,
                features=features,
                radius=1,
                max_samples=None,
                nan_threshold=0.3,
                impute_strategy="median"
            )
            # print("Total de trades similares: ", trades_raio[0])
            # print("Total de trades similares: ", len(trades_raio))


            # 🟠 Gera a lista de ranking com base nos similares
            from strategy_backtest_runner import strategy_runner

            RUNNER_CONFIG['PROPORCAO_TESTE'] = 0.001
            count_strategies = 1
            timestamp = dir_model
            # for i in range(1, count_strategies + 1):
            get_core = strategy_runner(timestamp,count_strategies,trades_raio,RUNNER_CONFIG)
            # print(f"🟠 getCore: {list(get_core['resumos'].keys())[0]}")

            # print(f"🟠 getCore--->: {get_core['resumos']}")

            # Opção 1: Pegar a primeira chave e depois o valor
            # primeira_chave = list(get_core['resumos'].keys())[0]
            # primeiro_objeto = get_core['resumos'][primeira_chave]
            # print(primeiro_objeto)        
            # core = []
            ranked = rank_strategies_from_dict(
                get_core['resumos'],
                weights={"expectancy":0.3,"profit_factor":0.3,"rentabilidade":0.2,"win_rate":0.2},
                method="rank",
                min_trades=5,             # piso mínimo
                dynamic_min=True,          # elevar min_trades até o quantil (ex.: mediana)
                dynamic_q=0.50,
                dedup=True,
                trade_penalty="sqrt",      # "none" | "linear" | "sqrt" | "logistic"
                trade_ref=20,              # referência: atinge ~peso 1 em ~20 trades (depende do modo)
                trade_cap=1.0,
                top_k=20
            )
            if ranked.empty:
                # return False, "Estratégia não atendida"
                core_unificado = list(get_core['resumos'].keys())[0]
                # print(get_core['resumos'])
                core_lista = core_unificado.split('_')
            else:
                # print(ranked.head(10))
                print("ranked--->: ", ranked.iloc[0]['strategy_id'])
                core_lista = [ranked.iloc[0]['strategy_id']]

            count = 0
            # 🟠 Limpa o cache de predições antes do laco de cada trade
            trade["_xgb_cache"] = {}
            for core in core_lista:
                verifica_xgb = verificar_predicao(trade, "modelos/" + dir_model + "/" + core + ".json")
                if verifica_xgb > parametros['corte']['min']:
                    count += 1
            if count == len(core_lista):
                return True, "Estratégia atendida"

            return False, "Estratégia não atendida"
        finally:
            icon = "❌"
            if (verifica_xgb > 0 and variacao > 0) or (verifica_xgb < 0 and variacao < 0) or (verifica_xgb == 0 and variacao == 0):
                icon = "✅"
            print("🔸 Predicao: ", verifica_xgb)
            print(f"{icon} Variacao: {variacao}")

            salvar_predicao(trade, verifica_xgb)
    # 🔺
    elif tipo == 1000:
        # return True, "Estratégia atendida"

        try:
            if trade['entrada']['emAlta30mBtc'] == 1:
            # if trade['entrada']['emAlta5mBtc'] == 1 and trade['entrada']['adx'] > 20:
                return True, "Estratégia atendida"
            else:
                return False, "Estratégia não atendida"

        finally:
            resultado = 0
            salvar_predicao(trade, resultado)
    elif tipo == 0:
        try:
            # Aqui verificamos se a chave existe e se tem valor "real" (não None, não vazio, não zero)
            # if "force30m9" not in trade["entrada"] or not trade["entrada"]["force30m9"]:
            #     return False, "Estratégia não atendida"
                

            # print(trade["entrada"]["force30m9"])
            # return True, "Estratégia atendida"
            # print("saida: ", trade["saida"])
            verifica_xgb = verificar_predicao(trade, "modelos/" + dir_model + "/default/reg/ALL_FEATURES.json")
            # verifica_xgb = verificar_predicao(trade, "modelos/" + dir_model + "/cls/ALL_FEATURES.json")
            # print("verifica_xgb: ", verifica_xgb)
            if verifica_xgb > 0.5:
                icone2 = "✅" if(verifica_xgb > 0.5) else "❌"
                # print(f"{icone2} {icone} ")
                return True, "Estratégia atendida"
            else:
                return False, "Estratégia não atendida"
            # return False, "Estratégia não atendida"

        finally:
            resultado = verifica_xgb
            salvar_predicao(trade, resultado)
    # 🔻 padrão para achar melgore resultado por rentabilidade
    elif tipo == 11:
        
        try:

            # carregar_csv(dir_model, 1) # <----- mudar aqui
            # filtros = {
            #     "rentabilidade": {"min": 0}, # 5% / 0%
            #     # "win_rate": {"min": 50}, # 60%
            #     # "expectancy": {"min": 5} # 5%
            # }

            # resultados = filtrar_linhas(filtros, "strategy_id")
            # # print(resultados)
            # i = 0
            # confirma = 0
            # for resultado in resultados:
            #     # print("resultado: ", resultado)
            #     core_lista = resultado.split('_')
            #     # print(len(core_lista), core_lista)
            #     count = 0
            #     for core in core_lista:
            #         verifica_xgb = verificar_predicao(trade, "modelos/" + dir_model + "/" + core + ".json")
            #         # print(len(core_lista), core, verifica_xgb)
            #         if verifica_xgb > parametros['corte']['min']:
            #             count += 1
            #     confirma += verifica_xgb
            #     # if count == len(core_lista):
            #     #     confirma += 1
            #         # return True, "Estratégia atendida"
            #     if i == 0:
            #         break
            #     i += 1

            # pega o resultado dos percentis
            resultado = verifica_entrada(trade, parametros['data']['inicio'], parametros['data']['fim'])
            if resultado == True: # and confirma > 0
                print(f"{icone} ✅")
                return True, "Estratégia atendida"
            else:
                print(f"{icone} ❌")
                return False, "Estratégia não atendida"
        finally:
            resultado = 0
            salvar_predicao(trade, resultado)
    elif tipo == 1:
        verifica_xgb = 0
        try:
            verifica_xgb = verificar_predicao(trade, parametros['model_path'])
            if verifica_xgb > parametros['corte']['min']:
            # if media_resultados > parametros['corte']['min']:

                #  if variacao > 0:
                    # print(media_resultados)
                    # return True, "Estratégia atendida"
                return True, "Estratégia atendida"
        finally:
            # print("predicao salva: ", verifica_xgb)
            salvar_predicao(trade, verifica_xgb)

    # 🔻 padrão para achar melgore resultado por rentabilidade unificada
    elif tipo == 6:
        verifica_xgb = 0
        pred_array = []
        try:
            timestamp = "25_10_25-04-08"
            modelo = "modelos/" + timestamp + "/default/cls/_resultados_completos.csv"
            # print("modelo--> ", modelo)
            carregar_csv2(modelo,"", 1) # <----- mudar aqui

            resultados = [linha["core_inicial"] for linha in linhas_csv2 if "core_inicial" in linha]
            # print(resultados)
            i = 0
            confirma = 0
            for resultado in resultados:
                # print("resultado-->: ", resultado)
                verifica_xgb = verificar_predicao(trade, "modelos/" + timestamp + "/default/cls/" + resultado + ".json")
                pred_array.append(verifica_xgb)
                if i == 40:
                    break
                i += 1
            # print("confirma: ", confirma)
            media = np.mean(pred_array)
            # print("media-->: ", media)
            if media > 0.5:
                return True, "Estratégia atendida"

            return False, "Estratégia não atendida"
        finally:
            salvar_predicao(trade, media)
    # 🔺    
    else:
        cout = 0
        # print(f"🟠 Parametros: {parametros} tipo: {tipo}")
        for core in parametros['model_path']:
            resultado = verificar_predicao(trade, "modelos/" + parametros['timestamp'] + "/" + core + ".json")
            if resultado > parametros['corte']['min']:
                cout += 1

        if cout == len(parametros['model_path']):
            return True, "Estratégia atendida"
    # 🔺

    
    return False, "Estratégia não atendida"


# Função auxiliar para debug
def debug_strategy_validation(trade: Dict[str, Any], parametros: Dict[str, Any]) -> None:
    """
    Função para debug da validação da estratégia
    """
    print(f"\n🔍 DEBUG - Validando trade: {trade.get('symbol', '?')}")
    print(f"📊 Parâmetros da estratégia: {parametros}")
    
    pode_entrar, motivo = validate_strategy(trade, parametros)
    
    print(f"✅ Resultado: {'APROVADO' if pode_entrar else 'REJEITADO'}")
    print(f"📝 Motivo: {motivo}")
    print("-" * 50)
