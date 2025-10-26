import json
import xgboost as xgb
import numpy as np

# Cache global de modelos
modelos_carregados = {}

def carregar_modelo(nome_modelo):
    """Carrega modelo se não estiver no cache"""
    if nome_modelo not in modelos_carregados:
        # Carregar modelo
        bst = xgb.Booster()
        bst.load_model(f"{nome_modelo}")

        meta_path = nome_modelo.replace(".json", ".meta.json")
        
        # Carregar metadados
        with open(f"{meta_path}", 'r') as f:
            meta = json.load(f)
        
        modelos_carregados[nome_modelo] = {
            'modelo': bst,
            'modo': meta.get('modo', 'reg'),
            'features': meta['features'],
            'use_atr_target': meta.get('use_atr_target', False),
            'atr_col': meta.get('atr_col'),
            'clip_atr': meta.get('clip_atr')
        }
        # print(f"{nome_modelo} carregado")
    
    return modelos_carregados[nome_modelo]

def predizer(dados_trade, nome_modelo):
    """Faz predição simples"""

    try:
        # Carregar modelo (ou usar cache)
        modelo_info = carregar_modelo(nome_modelo)

        # # Debug: verificar features
        # print(f"Features do modelo {nome_modelo}: {modelo_info['features']}")
        # print(f"Features disponíveis: {list(dados_trade.keys())}")
        
        # # Verificar se todas as features existem
        # missing_features = [f for f in modelo_info['features'] if f not in dados_trade]
        # if missing_features:
        #     print(f"⚠️ Features ausentes: {missing_features}")
        #     return None
        
        # Preparar dados
        X = np.array([[dados_trade[f] for f in modelo_info['features']]])
        
        # Predição
        dtest = xgb.DMatrix(X)
        predicao = modelo_info['modelo'].predict(dtest)[0]
        
        # # Aplicar ATR se necessário
        # if modelo_info['use_atr_target'] and modelo_info['atr_col'] and modelo_info['atr_col'] in dados_trade:
        #     atr_value = dados_trade[modelo_info['atr_col']]
        #     predicao = predicao * atr_value
            
        #     if modelo_info['clip_atr']:
        #         predicao = np.clip(predicao, -modelo_info['clip_atr'] * atr_value, modelo_info['clip_atr'] * atr_value)
        # Aplicar ATR apenas para regressão (não faz sentido para classificação)
        modo = modelo_info.get('modo')  # default para regressão se não especificado
        print("modo: ", modo)
        if modo == 'reg' and modelo_info['use_atr_target'] and modelo_info['atr_col'] and modelo_info['atr_col'] in dados_trade:
            atr_value = dados_trade[modelo_info['atr_col']]
            predicao = predicao * atr_value
            
            if modelo_info['clip_atr']:
                predicao = np.clip(predicao, -modelo_info['clip_atr'] * atr_value, modelo_info['clip_atr'] * atr_value)
        

        return predicao
        
    except Exception as e:
        print(f"Erro na predição: {e}")
        return None


        # Exemplo de uso simples do preditor_simples.py

if __name__ == "__main__2":
    # Gerar dados fake para teste
    dados_fake = {
      "timestamp": 1720124400000,
      "rsi": 58.41,
      "rsi3c": 16.587,
      "rsi5c": 6.065,
      "rsi7c": 5.471,
      "adx": 21.04,
      "adx3c": -3.027,
      "adx5c": -10.835,
      "adx7c": -12.794,
      "atr": 0.639,
      "atr3c": -3.474,
      "atr5c": -4.198,
      "roc": 0.98,
      "roc3c": -9.259,
      "roc5c": -54.839,
      "roc7c": -54.839,
      "vwap": 0.08,
      "vwap3c": 0,
      "vwap5c": -91.111,
      "vwap7c": -91.111,
      "volume": -54.66,
      "volume3c": -27.83,
      "volume5c": -55.064,
      "volume7c": -13.262,
      "obv": -50.21,
      "obv3c": -132.252,
      "obv5c": -127.768,
      "obv7c": -120.396,
      "pb": 0.74,
      "pb3c": 34.545,
      "pb5c": 5.714,
      "pb7c": 1.37,
      "bandwidth": 2.868350335223665,
      "bandwidth3c": -10.869,
      "bandwidth5c": -20.639,
      "bandwidth7c": -22.561,
      "macd": 0.188,
      "macd3c": 28.767,
      "macd5c": -15.695,
      "macd7c": -23.577,
      "histograma": 0.073,
      "histograma3c": 17.742,
      "histograma5c": -59.89,
      "histograma7c": -76.299,
      "signal": 0.115,
      "signal3c": 35.294,
      "signal5c": 180.488,
      "signal7c": 285.484,
      "mfi": 64.98,
      "mfi3c": -4.819,
      "mfi5c": -12.142,
      "mfi7c": -17.684,
      "estocasticoK": 62.96296296296312,
      "estocasticoK3c": 57.407,
      "estocasticoK5c": -0.712,
      "estocasticoK7c": -4.47,
      "estocasticoD": 51.49270482603823,
      "estocasticoD3c": 6.477,
      "estocasticoD5c": -17.596,
      "estocasticoD7c": -34.009,
      "force5m20": 0.09,
      "force15m20": 0.32,
      "force30m20": -0.08,
      "force5m9": -0.02,
      "force15m9": 0.66,
      "force30m9": -0.26,
      "force5mBtc": -0.06,
      "force15mBtc": 0.18,
      "force30mBtc": 0.18,
      "force5m9Btc": -0.15,
      "force15m9Btc": 0.16,
      "force30m9Btc": 0.34,
      "emAlta": 0,
      "emAlta5m": 1,
      "emAlta15m": 1,
      "emAlta30m": 0,
      "emAltaBtc": 0,
      "emAlta5mBtc": 1,
      "emAlta15mBtc": 0,
      "emAlta30mBtc": 0,
      "adx30mBtc": 39.74618290814948,
      "adx15mBtc": 40.882615807952135,
      "mm20": 0.71,
      "mm50": 0.95,
      "lat10": 1,
      "lat15": 1,
      "lat20": 1,
      "lat10BTC": 1,
      "lat15BTC": 1,
      "lat20BTC": 2
    }

    nome_modelo = "15_08_25-16-16/model_core_volume_15_08_25-16-16"  # Altere para o nome do seu modelo

    resultado = predizer(dados_fake, nome_modelo)
    print(f"Predição para dados fake: {resultado}")
