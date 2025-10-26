from symbol import with_item
import pandas as pd
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from load_data import load_data
from backtest.percentis import calcularPercentis
from getSomeTrades import filter_similar_trades
# from backtest.percentis_run import extrair_cortes_dict
from backtest.percentis_core import simular_aplicacao_cortes
from backtest.percentis_indicadores import auto_select_indicadores_simples
from trade_similarity import find_similar_trades

def extrair_campos_objeto(objeto):
    """
    Extrai os campos de um objeto do STRATEGY_PARAMS e retorna no formato especificado.
    
    Args:
        objeto: O objeto do STRATEGY_PARAMS (ex: STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxA"]["indicadores"])
    
    Returns:
        Lista de dicionários no formato [{"nome": "campo", "min": True/False, "max": True/False}]
    """
    if not isinstance(objeto, dict):
        return []
    
    campos = []
    for nome_campo, config in objeto.items():
        campo_info = {"nome": nome_campo}
        
        if isinstance(config, dict):
            # Verifica se tem min e/ou max
            campo_info["min"] = "min" in config
            campo_info["max"] = "max" in config
        else:
            # Se não é um dicionário, assume que tem apenas um parâmetro
            campo_info["min"] = True
            campo_info["max"] = False
        
        campos.append(campo_info)
    
    return campos


STRATEGY_PARAMS = {
    # Preço rompe acima da MM20
    "precoAcimaMM20": {
        'btc30par30': {
            "adx": { "min": 0, "max": 100 },
            'adxA': {
                "mmbtc": {                
                    "force5mBtc": { "min": 0.05 },
                    "force15mBtc": { "min": 0.05 },
                    "force30mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m20": { "min": 0.05 },
                    "force15m20": { "min": 0.15 },
                    "force30m20": { "min": 0.15 },
                },
                    "indicadores": {
                        "adx": { "min": 22 },
                        "rsi3c": { "min": 18.35 },
                        "roc": { "min": 0 },
                        "vwap3c": { "min": 0 },
                    },
            },
            'adxB': {
                "mmbtc": {                
                    "force5mBtc": { "min": 0.05 },
                    "force15mBtc": { "min": 0.05 },
                    "force30mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m20": { "min": 0.05 },
                    "force15m20": { "min": 0.05 },
                    "force30m20": { "min": 0.05 },
                },
                "indicadores": {
                    "mfi": { "min": 23.09, "max": 62 },
                    "atr": { "min": 0.6 },
                    "signal": { "min": -0.35, "max": 1 },
                    "adx3c": { "min": -6 },
                    "estocasticoK": { "min": 41.82 },
                    "rsi5c": { "min": 1.69 },
                },
            },
            'adxC': {
                "mmbtc": {                
                    "force5mBtc": { "min": 0 },
                    "force15mBtc": { "min": 0 },
                    "force30mBtc": { "min": 0 },
                },
                "mmpar": {
                    "force5m20": { "min": 0.05 },
                    "force15m20": { "min": 0.25 },
                    "force30m20": { "min": 0.25 },
                },
                "indicadores": {
                    "adx": { "min": 16 },
                    "rsi": { "min": 52.99, "max": 64.35 },
                    "mfi": { "min": 18.09, "max": 69 },
                    "atr": { "min": 0.37 },
                    "signal": { "min": 0.15, "max": 2 },
                },
            }
        },
        'btc15par30': {
            "adx": { "min": 0, "max": 100 },
            'adxA': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                    "adx5c": { "min": -20 },
                    "atr": { "min": 0.32, "max": 2.25 },
                    "atr5c": { "min": -28.86, "max": -3 },
                },
            },
            'adxB': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                    "atr": { "min": 0.21 },
                    "roc": { "min": 0.1 },
                    "obv3c": { "min": 1.43 },
                    "rsi": { "min": 56.45, "max": 61.81 }
                },
            },
        },
        'btc15par15': {
            "adx": { "min": 0, "max": 100 },
            'adxA': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                    "macd": { "min": 0.1 },
                    "rsi": { "min": 20.93, "max": 56 },
                    "rsi5c": { "min": -3 },
                },
            },
            'adxB': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                      "rsi": { "min": 44, "max": 64.35 },
                      "atr": { "min": 0.6 },
                      "signal": { "min": -0.35, "max": 1 },
                      "adx3c": { "min": -6 },
                      "estocasticoK": { "min": 41.82 },
                      "rsi5c": { "min": -1.31 },
                      "force15m9": { "min": -0.5 }
                },
            },
        },
        'btc15par5': {
            "adx": { "min": 0, "max": 100 },
            'adxA': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                      "atr": { "min": 0.37 },
                      "signal": { "min": 0.06 },
                      "adx3c": { "min": -9 },
                },
            },
            'adxB': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                      "force15m9": { "min": 0, "max": 1.31 },
                      "macd": { "min": 0.01 },
                      "rsi": { "min": 24.93, "max": 56 },
                      "rsi5c": { "min": -3 },
                },
            },
        },
        'btc5par5': {
            "adx": { "min": 0, "max": 100 },
            'adxA': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                      "signal": { "min": 0.15 },
                      "adx3c": { "min": -9 },
                      "estocasticoK": { "min": 41.82 },
                      "obv3c": { "min": 0, "max": 9332.71 },
                      "vwap3c": { "min": 0 }
                },
            },
            'adxB': {
                "mmbtc": {                
                    "force5m9Btc": { "min": 0.15 },
                    "force15mBtc": { "min": 0.15 },
                },
                "mmpar": {
                    "force5m9": { "min": 0.15 },
                    "force15m20": { "min": 0.15 },
                },
                "indicadores": {
                      "atr": { "min": 0.21 },
                      "roc": { "min": 0.1 },
                      "obv3c": { "min": 1.43, "max": 3582.64 },
                      "rsi": { "min": 56.45, "max": 61.81 }
                },
            },
        }
    }
}


def calcular_timestamp_inicial_dias(timestamp_atual: int, dias_atras: int) -> int:
    """
    Calcula o timestamp inicial de X dias atrás com base no timestamp atual.
    
    Parameters
    ----------
    timestamp_atual : int
        Timestamp atual em milissegundos
    dias_atras : int
        Quantidade de dias para voltar no tempo
        
    Returns
    -------
    int
        Timestamp inicial (início do dia) de X dias atrás
        
    Examples
    --------
    >>> timestamp_atual = 1719878400000  # 2 out 2024 00:00:00
    >>> timestamp_15_dias_atras = calcular_timestamp_inicial_dias(timestamp_atual, 15)
    >>> # Retorna timestamp do início do dia de 17 set 2024 00:00:00
    """
    # Constantes para conversão
    MILISSEGUNDOS_POR_DIA = 24 * 60 * 60 * 1000  # 86.400.000 ms
    
    # Calcula quantos milissegundos voltar
    milissegundos_voltar = dias_atras * MILISSEGUNDOS_POR_DIA
    
    # Subtrai do timestamp atual
    timestamp_dias_atras = timestamp_atual - milissegundos_voltar
    
    return timestamp_dias_atras

def verificarParametros(trades_entrada, parametrosBase, verificarTodosJuntos = False):
    matchCount = 0
    
    for chave, valor in parametrosBase.items():
        # print(f"chave: {chave}, valor: {valor}, trades_entrada: {trades_entrada[chave]}")
        if chave not in trades_entrada:
            print(f"Parâmetro {chave} não encontrado no trades_entrada")
            return False
    
        valor_trade = trades_entrada[chave]
        
        # Verificar se o valor existe e não é None
        if valor_trade is None or pd.isna(valor_trade):
            print(f"Parâmetro {chave} tem valor None ou NaN")
            return False

        if isinstance(valor, dict):
            if "min" in valor and valor_trade <= valor["min"]:
                if not verificarTodosJuntos:
                    return True
                matchCount += 1
            if "max" in valor and valor_trade >= valor["max"]:
                if not verificarTodosJuntos:
                    return True
                matchCount += 1
        elif valor_trade == valor:
            if not verificarTodosJuntos:
                return True
            matchCount += 1

    if verificarTodosJuntos and matchCount == len(parametrosBase):
        return True
    
    return False

def decidir_usar_faixa(faixa_info: dict,
                       min_trades: int = 80,
                       min_expectancy: float = 0.0,
                       min_profit_factor: float = 1.05) -> bool:
    """
    Decide se uma faixa é confiável para uso,
    baseado em métricas já calculadas.
    """
    if not faixa_info:
        return False

    n = faixa_info.get("nTrades", 0)
    metr = faixa_info.get("metricas", {}) or {}

    if n < min_trades:
        return False
    if metr.get("expectancy", -999) <= min_expectancy:
        return False
    if metr.get("profitFactor", -999) < min_profit_factor:
        return False

    return True

def extrair_cortes_dict(res: dict, indicadores_cfg: list[dict]) -> dict:
    """
    Gera dicionário simples com min/max respeitando a config inicial dos indicadores.

    Exemplo de saída:
    {
        "adx": {"min": 22},
        "rsi3c": {"min": 18.35},
        "roc": {"max": 1.2},
    }
    """
    # indexa configs por nome
    cfg_map = {}
    for cfg in indicadores_cfg:
        nome = cfg.get("nome")
        if nome:
            cfg_map[nome] = {"min": cfg.get("min", False), "max": cfg.get("max", False)}

    saida = {}
    mp = res.get("melhoresPorIndicador", {}) or {}

    for ind, info in mp.items():
        tipo = info.get("tipoFaixa")
        d = {}

        # pega config declarada
        cfg = cfg_map.get(ind, {"min": True, "max": True})
        usar_min, usar_max = cfg["min"], cfg["max"]

        if tipo == "min" and usar_min:
            val = info.get("limiteInferior") or info.get("limiteSuperior")
            if val is not None:
                d["min"] = float(val)

        elif tipo == "max" and usar_max:
            val = info.get("limiteSuperior") or info.get("limiteInferior")
            if val is not None:
                d["max"] = float(val)

        elif tipo == "range":
            lo = info.get("limiteInferior")
            hi = info.get("limiteSuperior")
            if usar_min and lo is not None:
                d["min"] = float(lo)
            if usar_max and hi is not None:
                d["max"] = float(hi)

        if d:  # só adiciona se tiver algo
            saida[ind] = d

    return saida

def verifica_entrada(trades, inicio, fim):

    icone = "✅" if(trades["porcentagemVariacao"] > 0) else "❌"

    # 🟠 verifica lateralizacao no cruzamento de mm
    if trades["entrada"]["emAlta"] == 0:
        return False

# inicio aqui
# -------------
    if 1 == 1:

        # 🟠 verifica lateralizacao no cruzamento de mm
        if (trades["entrada"]["lat10"] >= 2 or trades["entrada"]["lat15"] >= 3):
            return False

        # 🟠 verifica se BTC está em alta de 5m e 15m
        # 🔴 verifica se BTC está em alta de 5m, 15m e 30m 
        if (trades["entrada"]["emAltaBtc"] == 1 and trades["entrada"]["emAlta"] == 1):

            # 🟠 ADX < 22
            if(trades["entrada"]["adx30mBtc"] < 22): #return false

                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxA"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxA"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxA"]["indicadores"])

            # 🟠 ADX > 42
            elif (trades["entrada"]["adx30mBtc"] > 42):   #return false

                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxC"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxC"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxC"]["indicadores"])

            # 🟠 ADX entre 22 e 42
            else:
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxB"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxB"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxB"]["indicadores"])

        # 🔴 verifica se BTC está em alta de 5m, 15m 
        elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta15mBtc"] == 1 and trades["entrada"]["emAlta"] == 1):

            if(trades["entrada"]["adx30mBtc"] < 22):
                
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxA"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxA"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxA"]["indicadores"])

            else:  
                
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxB"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxB"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxB"]["indicadores"])

        elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta15mBtc"] == 1 and trades["entrada"]["emAlta5m"] == 1 and trades["entrada"]["emAlta15m"] == 1):

            if(trades["entrada"]["adx30mBtc"] < 22):
                
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxA"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxA"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxA"]["indicadores"])
                
            else:  
                
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxB"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxB"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxB"]["indicadores"])

        elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta15mBtc"] == 1 and trades["entrada"]["emAlta5m"] == 1):

            if(trades["entrada"]["adx30mBtc"] < 22):
                
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxA"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxA"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxA"]["indicadores"])

            else:  
                
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxB"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxB"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxB"]["indicadores"])

        elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta5m"] == 1):

            if(trades["entrada"]["adx30mBtc"] < 22):

                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxA"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxA"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxA"]["indicadores"])

            else:  
                
                mmforce_btc = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxB"]["mmbtc"])
                mmforce_par = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxB"]["mmpar"])
                indicadores = extrair_campos_objeto(STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxB"]["indicadores"])

        else:
            return False

# fim aqui
# -------------

    # 🟠 verifica lateralizacao no cruzamento de mm
    # if (trades["entrada"]["lat10"] >= 2 or trades["entrada"]["lat15"] >= 3):
    #     return False
    inicio2 = calcular_timestamp_inicial_dias(trades["entrada"]["timestamp"], 30)
    fim2 = trades["entrada"]["timestamp"] - 300000
    # 🟠 Carregar dados de teste
    dados_json_treino, dados_json_teste = load_data(inicio2, fim2, inicio2, fim2, "trades0.json", {}) #"emAlta": 1
    # dados_json_treino3, dados_json_teste3 = load_data(inicio, fim2, inicio, fim2, "trades0_b.json", {"emAlta": 1})
    # dados_unificados = dados_json_treino + dados_json_treino3
    dados_unificados = dados_json_treino
    
    # 🟠 Definir features
    pesos = {
                "emAlta": 2000.0,
                # "emAlta5m": 2000.0,
                # "emAlta15m": 2000.0,
                # "emAlta30m": 2000.0,
                # "emAlta5mBtc": 2000.0,
                # "emAlta15mBtc": 2000.0,
                # "emAlta30mBtc": 2000.0,
                "adx30mBtc": 5.0,   # 5 força maior proximidade 
                "force15m9Btc": 1.0,      # 1 deixa mais flexível
                # "force15m9": 1.0,      # 1 deixa mais flexível
            }
    features = list(pesos.keys()) #['adx30mBtc', 'force15m9Btc']
    # features = ['adx30mBtc', "emAlta15mBtc", 'force15m9Btc']

    minTradesFaixa = 100

    # # 🟠 Filtrar dados de teste
    trades_raio = dados_json_teste
    # # trades_raio = filter_similar_trades(
    # trades_raio = find_similar_trades(
    #     trades_data=dados_unificados,
    #     query_trade=trades,
    #     features=features,
    #     radius=1,
    #     k=None, #max_samples
    #     nan_threshold=0.3,
    #     imputer_strategy="median",
    #     feature_weights=pesos
    # )
    # amostras = len(trades_raio)
    # # print(f"{icone} amostras: {len(trades_raio)}")
    # print(f" - {len(trades_raio)} ")
    # # if amostras < minTradesFaixa:
    # #     return False

    # if amostras >= 1000:
    #     minTradesFaixa = 300
    # elif amostras > 500:
    #     minTradesFaixa = 200
    # elif amostras > 200:
    #     minTradesFaixa = 100
    # elif amostras > 100:
    #     minTradesFaixa = 50
    # elif amostras > 50:
    #     minTradesFaixa = 25
    # elif amostras > 25:
    #     minTradesFaixa = 10
    # elif amostras >= 10:
    #     return False
    
    # 🟠 Definir indicadores
    # indicadores = [
    #     {"nome": "rsi3c", "min": True},   # , "max": True # testa min, max e (por padrão) ranges também
    #     {"nome": "adx", "min": True},
    #     {"nome": "roc", "min": True},
    #     {"nome": "vwap3c", "min": True},
    # ]
    blacklist = { 
        'vwap7c', 
        'force5m20', 
        'force15m20', 
        'force30m20', 
        'force5m9', 
        'force15m9', 
        'force30m9',
        'force5mBtc',
        'force15mBtc',
        'force30mBtc',
        'force5m9Btc',
        'force15m9Btc',
        'force30m9Btc',
        'emAlta5m',
        'emAlta15m',
        'emAlta30m',
        'emAlta5mBtc',
        'emAlta15mBtc',
        'emAlta30mBtc',
        'mm20',
        'mm50',
        'lat10',
        'lat15',
        'lat20',
        'lat10BTC',
        'lat15BTC',
        'lat20BTC'
    }
    # indicadores = auto_select_indicadores_simples(trades_raio, vencedorPor="lucro", topK=5, blacklist=blacklist)
    # print("indicadores: ", indicadores)


    whitelist_par = { 
        'force5m20', 'force15m20', 'force30m20', 'force5m9', 'force15m9', 'force30m9'
    }
    whitelist_btc = { 
        'force5mBtc', 'force15mBtc', 'force30mBtc', 'force5m9Btc', 'force15m9Btc', 'force30m9Btc',
    }    
    # mmforce_par = auto_select_indicadores_simples(trades_raio, vencedorPor="lucro", topK=3, whitelist=whitelist_par)
    # mmforce_btc = auto_select_indicadores_simples(trades_raio, vencedorPor="lucro", topK=3, whitelist=whitelist_btc)

    
    # print("mmforce: ", mmforce)

    op = {
        "vencedorPor": "lucro",
        "percentis": [5,10,25,50,75,90,95],  # pode omitir (default)
        "buscaDinamica": True,
        "objetivo": "expectancy",
        "minTradesFaixa": minTradesFaixa,
        "removerOutliers": True,
        "ordem": "recent-first",  # respeita recência dentro do escopo recebido
        "testarRanges": True,
        # "maxWinnersAnalise:": 80,
        # "exigirLiftMinimo": True, "liftMinimo": 0.02,  # ligue quando quiser forçar ganhos mínimos
    }

    res = calcularPercentis(trades_raio, indicadores, op)
    cortes = extrair_cortes_dict(res, indicadores)

    res_force_par = calcularPercentis(trades_raio, mmforce_par, op)
    cortes_force_par = extrair_cortes_dict(res_force_par, mmforce_par)

    res_force_btc = calcularPercentis(trades_raio, mmforce_btc, op)
    cortes_force_btc = extrair_cortes_dict(res_force_btc, mmforce_btc)

    # print("res_force: ", res_force)
    # print("cortes_force: ", cortes_force)
    # print(res["autoSelectInfo"])
    # print("cortes core: ", cortes)
    # print("cortes: ", len(cortes))

    if len(cortes) < 3:
        return False

    # faixa_rsi = res["melhoresPorIndicador"].get("rsi3c")
    # metr = faixa_rsi.get("metricas", {}) or {}
    # print(metr["expectancy"])

    # if decidir_usar_faixa(faixa_rsi, min_trades=10, min_expectancy=0.01, min_profit_factor=0.1):
    #     print("✅ Faixa do RSI é confiável, pode usar.")
    # else:
    #     print("❌ Faixa do RSI não passou no gate, melhor não usar.")  

    # Suponha que você já tenha:
    # df_trades  -> DataFrame com os trades (mesmo escopo usado no calcularPercentis)
    # res        -> saída de calcularPercentis(...)
    # print("trades_raio: ", len(trades_raio))
    # 1) usar TODOS os indicadores que têm faixa:

    # inicia aqui

    # # 🟠 Carregar dados de teste
    # dados_json_treino2, dados_json_teste2 = load_data(inicio, fim2, inicio, fim2, "trades0_b.json", {"emAlta": 1})
    # dados_json_treino4, dados_json_teste4 = load_data(inicio, fim2, inicio, fim2, "trades0_b.json", {"emAlta": 1})
    # dados_unificados4 = dados_json_treino2 + dados_json_treino4
    # 🟠 Filtrar dados de teste
    # trades_raio2 = filter_similar_trades(
    # trades_raio2 = find_similar_trades(
    #     trades_data=dados_unificados,
    #     query_trade=trades,
    #     features=features,
    #     radius=1,
    #     k=None, #max_samples
    #     nan_threshold=0.3,
    #     imputer_strategy="median",
    #     feature_weights=pesos
    # )

    # # 🟠 Simular cortes
    # out = simular_aplicacao_cortes(dados_unificados, res, indicadores_cfg=indicadores, combinacao="AND", report_baseline=True,diagnostico=True)

    # # print("expectancy: ", out["metricas"]["expectancy"])
    # # print(out["diagnostico"]["resto_final"])
    # # for r in out["diagnostico"]["resumo"]:
    # #     print(r)  # vê onde o AND zera

    # # 🟠 Printar resultados
    # expectancy_sub = out["metricas"]["expectancy"]
    # PF_sub = out["metricas"]["profitFactor"]
    # winrate_sub = out["metricas"]["winrate"]
    # # score = expectancy_sub + 0.5*PF_sub + 0.25*winrate_sub
    # # # icone = "✅" if(trades["porcentagemVariacao"] > 0) else "❌"
    # print(round(expectancy_sub, 2), round(PF_sub, 2))
    # # print(f"{icone}", expectancy_sub, PF_sub, winrate_sub)

    # # # 🟠 Filtrar entrada por cortes
    # # print(f"{icone} score: ", score)
    # # if score < 0.5:
    # if expectancy_sub < 0.1 and PF_sub < 1:
    #     return False

    # # termina aqui

    # # 2) usar um subconjunto específico (seu "core"):
    # core = ["rsi3c", "adx", "roc", "vwap3c", "mm50"]
    # out_core = aplicar_core_indicadores(trades_raio, res, indicadores=core, min_trades=120)
    # if out_core["ok"]:
    #     print("Conjunto aprovado:", out_core["metricas"], "lift:", out_core["lift"])
    # else:
    #     print("Reprovado:", out_core["motivo"], "n:", out_core["nTrades"], "faltantes:", out_core["faltantes"])

    verifica_force_par = verificarParametros(trades["entrada"], cortes_force_par, False)
    verifica_force_btc = verificarParametros(trades["entrada"], cortes_force_btc, False)
    verifica_indicadores =verificarParametros(trades["entrada"], cortes, True)
    # if (mmbtc == True or mmpar == True or indicadores == True):
    if (verifica_indicadores == True or verifica_force_par == True or verifica_force_btc == True):
    # if (verifica_indicadores == True):
        return False

    return True