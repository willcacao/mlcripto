import pandas as pd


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

def verificarParametros(trades_entrada, parametrosBase, verificarTodosJuntos = False):
    matchCount = 0
    
    for chave, valor in parametrosBase.items():
        print(f"chave: {chave}, valor: {valor}, trades_entrada: {trades_entrada[chave]}")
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


def verifica_entrada(trades):

    # 🟠 verifica lateralizacao no cruzamento de mm
    if (trades["entrada"]["lat10"] >= 2 or trades["entrada"]["lat15"] >= 3):
        return False

    # 🟠 verifica se BTC está em alta de 5m e 15m
    # 🔴 verifica se BTC está em alta de 5m, 15m e 30m 
    if (trades["entrada"]["emAltaBtc"] == 1 and trades["entrada"]["emAlta"] == 1):

        # 🟠 ADX < 22
        if(trades["entrada"]["adx30mBtc"] < 22): #return false

            # mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxA"]["mmbtc"], True)
            # mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxA"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxA"]["indicadores"], False)
            # if (mmbtc == True or mmpar == True or indicadores == True):
            if (indicadores == True):
                return False

        # 🟠 ADX > 42
        elif (trades["entrada"]["adx30mBtc"] > 42):   #return false

            # mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxC"]["mmbtc"], True)
            # mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxC"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxC"]["indicadores"], False)
            # if (mmbtc == True or mmpar == True or indicadores == True):
            if (indicadores == True):
                return False

        # 🟠 ADX entre 22 e 42
        else:
            # mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxB"]["mmbtc"], True)
            # mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxB"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc30par30"]["adxB"]["indicadores"], False)
            # if (mmbtc == True or mmpar == True or indicadores == True):
            if (indicadores == True):
                return False

    # 🔴 verifica se BTC está em alta de 5m, 15m 
    elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta15mBtc"] == 1 and trades["entrada"]["emAlta"] == 1):
        return False 
        if(trades["entrada"]["adx30mBtc"] < 22):
            
            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxA"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxA"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxA"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False

        else:  
            
            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxB"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxB"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par30"]["adxB"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False

    elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta15mBtc"] == 1 and trades["entrada"]["emAlta5m"] == 1 and trades["entrada"]["emAlta15m"] == 1):
        return False
        if(trades["entrada"]["adx30mBtc"] < 22):
            
            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxA"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxA"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxA"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False
            
        else:  
            
            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxB"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxB"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par15"]["adxB"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False

    elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta15mBtc"] == 1 and trades["entrada"]["emAlta5m"] == 1):
        return False
        if(trades["entrada"]["adx30mBtc"] < 22):
            
            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxA"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxA"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxA"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False

        else:  
            
            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxB"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxB"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc15par5"]["adxB"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False

    elif (trades["entrada"]["emAlta5mBtc"] == 1 and trades["entrada"]["emAlta5m"] == 1):
        return False
        if(trades["entrada"]["adx30mBtc"] < 22):

            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxA"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxA"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxA"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False

        else:  
            
            mmbtc = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxB"]["mmbtc"], True)
            mmpar = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxB"]["mmpar"], True)
            indicadores = verificarParametros(trades["entrada"], STRATEGY_PARAMS["precoAcimaMM20"]["btc5par5"]["adxB"]["indicadores"], False)
            if (mmbtc == True or mmpar == True or indicadores == True):
                return False

    else:
        return False

    return True