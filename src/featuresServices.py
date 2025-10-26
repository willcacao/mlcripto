from coreFinderService import run_core_finder
import pandas as pd


#16 indicadores
indicadores = [
        "rsi1c",
        "adx1c",
        "atr1c",
        "roc1c",
        "vwap1c",
        "volume1c",
        "obv1c",
        "pb1c",
        "bandwidth1c",
        "macd1c",
        "histograma1c",
        "signal1c",
        "mfi1c",
        "estocasticoK1c",
        "estocasticoD1c",
        "adxBtc30m1c",
    ]

#35 indicadores
slopes = [
        "rsi3c", "rsi6c",
        "adx3c", "adx6c",
        "atr3c", "atr6c",
        "roc3c", "roc6c",
        "vwap3c", "vwap6c",
        "volume3c", "volume6c",
        "obv3c", "obv6c",
        "pb3c", "pb6c",
        "bandwidth3c", "bandwidth6c",
        "macd3c", "macd6c",             
        "histograma3c", "histograma6c",
        "signal3c", "signal6c",
        "mfi3c", "mfi6c",
        "estocasticoK3c", "estocasticoK6c",
        "estocasticoD3c", "estocasticoD6c",
        "adxBtc30m3c", "adxBtc30m6c",
        "adxBtc30m_di1c", "adxBtc30m_di3c", "adxBtc30m_di6c",
    ]

# 12 indicadores
force = [
        "force5m20", # mm20
        "force15m20",
        "force30m20",
        "force5m9", # mm9
        "force15m9",
        "force30m9",
        "force5mBtc", # mm20 BTC
        "force15mBtc",
        "force30mBtc",
        "force5m9Btc", # mm9 BTC
        "force15m9Btc",
        "force30m9Btc",
    ]

# 8 indicadores
tendencia = [
        "emAlta", # em alta
        "emAlta5m",
        "emAlta15m",
        "emAlta30m",
        "emAltaBtc", # em alta BTC
        "emAlta5mBtc",
        "emAlta15mBtc",
        "emAlta30mBtc",
    ]

# 4 indicadores
mm = [
        "mm9_1c", # mm9
        "mm20_1c", # mm20
        "mm50_1c", # mm50
        "mm20_1cBtc", # mm20 BTC
    ]

# 6 indicadores
mm_slopes = [
        "mm9_3c", "mm9_6c", # mm9
        "mm20_3c", "mm20_6c", # mm20
        "mm50_3c", "mm50_6c", # mm50
    ]

# 6 indicadores
lateralizacao = [
    "lat10", # lat
    "lat15",
    "lat20",
    "lat10BTC", # lat BTC
    "lat15BTC",
    "lat20BTC",
    ]

# 36 indicadores
flags = [
                "btc_up", # btc_up
                "roc_up_alinhado", # roc_up_alinhado
                "pb_up_alinhado", # pb_up_alinhado
                "btc_vies_acelera", # btc_vies_acelera
                "roc_up_reforcado", # roc_up_reforcado
                "emAltaCount", # emAltaCount
                "impulso_com_alinhamento", # impulso_com_alinhamento
                "breakout_vol", # breakout_vol
                "reversao_com_silencio", # reversao_com_silencio
                "squeeze_setup", # squeeze_setup
                "squeeze_alinhado_btc", # squeeze_alinhado_btc
                "breakout_thrust", # breakout_thrust
                "div_obv", # div_obv
                "compra_sobre_vwap", # compra_sobre_vwap
                "venda_sob_vwap", # venda_sob_vwap
                "gatilho_kd_oversold", # gatilho_kd_oversold
                "gatilho_kd_overbought", # gatilho_kd_overbought
                "hist_cross_up", # hist_cross_up
                "hist_cross_down", # hist_cross_down
                "macd_cross_up", # macd_cross_up
                "macd_cross_down", # macd_cross_down
                "k_cross_up", # k_cross_up
                "k_cross_down", # k_cross_down
                "k_overbought", # k_overbought
                "k_oversold", # k_oversold
                "mfi_overbought", # mfi_overbought
                "mfi_oversold", # mfi_oversold
                "impulso_peso_adx", # impulso_peso_adx
                "pb_peso_adx", # pb_peso_adx
                "roc_peso_btc", # roc_peso_btc
                "roc_snr", # roc_snr
                "rsi_dist_peso_adx", # rsi_dist_peso_adx
                "reversao_vwap_bw", # reversao_vwap_bw
                "breakout_pb_vol", # breakout_pb_vol
                "divergencia_obv", # divergencia_obv
    ]

# 117 indicadores
all = [
    *indicadores,
    *slopes,
    *force,
    *tendencia,
    *mm,
    *mm_slopes,
    *lateralizacao,
    *flags,
    ]

elegibles = [
    *slopes,
    *force,
    *tendencia,
    *mm,
    *mm_slopes,
    *lateralizacao,
    *flags,
    ]

base = [
        "signal1c", "volume1c",
    ]   

def getStartFeaturesList():
    coreFeatures = []
    for f in elegibles:
        coreFeatures.append(base + [f])
    return coreFeatures

def getStartFeatures(dados_curados,name_modelo,name_dir,modo):
    # pega os nomes dos indicadores elegiveis
    featuresList = getStartFeaturesList()

    resultados = []
    # executa o core finder para cada base + indicador elegivel
    for f in featuresList:
        resultado_parcial = run_xgb(dados_curados,name_modelo,name_dir,modo,f)

        resultado_feature_importance = resultado_parcial["feature_importance"]
        
        # Filtra apenas a linha da feature específica (último elemento de f)
        feature_name = f[-1]  # pega o último indicador da lista
        linha_feature = resultado_feature_importance[resultado_feature_importance['feature'] == feature_name]
        print("--> ",linha_feature)
        # adiciona apenas a linha filtrada (sem repetir o cabeçalho)
        resultados.append(linha_feature)

    # Concatena todas as linhas em um único DataFrame (cabeçalho apenas uma vez)
    df_final = pd.concat(resultados, ignore_index=True)
    
    # Ordena pela coluna gain_normalized do maior para o menor
    df_final = df_final.sort_values(by='gain_normalized', ascending=False).reset_index(drop=True)
    
    print("Resultado final (ordenado por gain_normalized):")
    print(df_final[:20])
    
    # Salva o resultado em CSV na pasta modelos
    import os
    csv_path = os.path.join(f'modelos/{name_dir}', f'ranking_features_{name_modelo}.csv')
    df_final.to_csv(csv_path, index=False)
    print(f"\nCSV salvo em: {csv_path}")
    
    # pega a lista final e ordena por maior nota 
    # salva a lista total em csv
    # corta no topx
    # adiciona o core de indicadores ao resultado final
    # retorna a lista completa

    return df_final

def getCuratorFeatures(dados_curados,name_modelo,name_dir,modo):

    print("indicadores --> ",indicadores)
    resultados = []
    # executa o core finder para cada base + indicador elegivel
    for f in indicadores:
        print("--> ",f)
        resultado_parcial = run_xgb(dados_curados,name_modelo,name_dir,modo,[f])

        resultado_feature_importance = resultado_parcial["feature_importance"]
        
        # Filtra apenas a linha da feature específica (último elemento de f)
        fi = [f]
        feature_name = fi[-1]  # pega o último indicador da lista
        linha_feature = resultado_feature_importance[resultado_feature_importance['feature'] == feature_name]
        print("2 --> ",linha_feature)
        # adiciona apenas a linha filtrada (sem repetir o cabeçalho)
        resultados.append(linha_feature)

    # Concatena todas as linhas em um único DataFrame (cabeçalho apenas uma vez)
    df_final = pd.concat(resultados, ignore_index=True)
    
    # Ordena pela coluna gain_normalized do maior para o menor
    df_final = df_final.sort_values(by='gain', ascending=False).reset_index(drop=True)
    
    print("Resultado final (ordenado por gain_normalized):")
    print(df_final[:20])
    
    # Salva o resultado em CSV na pasta modelos
    import os
    csv_path = os.path.join(f'modelos/{name_dir}', f'ranking_curator_features_{name_modelo}.csv')
    df_final.to_csv(csv_path, index=False)
    print(f"\nCSV salvo em: {csv_path}")
    
    # pega a lista final e ordena por maior nota 
    # salva a lista total em csv
    # corta no topx
    # adiciona o core de indicadores ao resultado final
    # retorna a lista completa

    return df_final


def run_xgb(dados_curados,name_modelo,name_dir,modo,indicadores):
    # 🟠 Executar core finder
    config = {
        'target_indicadores': indicadores,
        'MODO': modo,
        'TEST_ALL_TOGETHER': 'True',
        'SAVE': False
    }
    return run_core_finder(config,dados_curados,name_modelo,name_dir)


if __name__ == "__main__":
    print(getStartFeaturesList())