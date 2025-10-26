# xgb4-corefinder3-ok.py - essa versão é muito melhorada, verifica se melhora e insere um novo indicador. Recicla o core até estabilizar. Não descarta o indicador, ele volta para a lista inicial.
import os
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime
from xgboost import XGBRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# ===========================

# Configurações iniciais
# ===========================
N_SPLITS = 5
SEED = 42
TESTE_COM_INDICADORES = True  # Se False, usa todos os indicadores no core e para

# ===========================
# Parâmetros do modelo XGBoost
# ===========================
XGB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 3,
    'learning_rate': 0.1,
    'random_state': SEED,
    'verbosity': 0
}

def fc_modelo():
    return XGBRegressor(**XGB_PARAMS)


def timestamp():
    return datetime.now().strftime("%d_%m_%y-%H-%M")

# ===========================
# Carregamento e pré-processamento
# ===========================
with open("trades.json", "r") as f:
    raw = json.load(f)

entradas = [x["entrada"] for x in raw["data"]]
variacoes = [x["porcentagemVariacao"] for x in raw["data"]]

# DataFrame principal
X_full = pd.DataFrame(entradas)
y = np.array(variacoes)

# Remove colunas 100% nulas
X_full.dropna(axis=1, how="all", inplace=True)

# ===========================
# Core inicial e indicadores-alvo definidos manualmente
# ===========================
core = ['atr']

target_indicadores = [
    'rsi',
    'rsi3c',
    'rsi5c',
    'rsi7c',
    'adx',
    'adx3c',
    'adx5c',
    'adx7c',
    'atr',
    'atr3c',
    'atr5c',
    'roc',
    'roc3c',
    'roc5c',
    'roc7c',
    'vwap',
    'vwap3c',
    'vwap5c',
    'vwap7c',
    'volume',
    'volume3c',
    'volume5c',
    'volume7c',
    'obv',
    'obv3c',
    'obv5c',
    'obv7c',
    'pb',
    'pb3c',
    'pb5c',
    'pb7c',
    'bandwidth',
    'bandwidth3c',
    'bandwidth5c',
    'bandwidth7c',
    'macd',
    'macd3c',
    'macd5c',
    'macd7c',
    'histograma',
    'histograma3c',
    'histograma5c',
    'histograma7c',
    'signal',
    'signal3c',
    'signal5c',
    'signal7c',
    'mfi',
    'mfi3c',
    'mfi5c',
    'mfi7c',
    'estocasticoK',
    'estocasticoK3c',
    'estocasticoK5c',
    'estocasticoK7c',
    'estocasticoD',
    'estocasticoD3c',
    'estocasticoD5c',
    'estocasticoD7c',
    'adx30mBtc',
    # 'adx15mBtc',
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
    # 'emAlta5m',
    # 'emAlta15m',
    # 'emAlta30m',
    # 'emAlta5mBtc',
    # 'emAlta15mBtc',
    # 'emAlta30mBtc',
    # 'mm20',
    # 'mm50',
    # 'lat10',
    # 'lat15',
    # 'lat20',
    # 'lat10BTC',
    # 'lat15BTC',
    # 'lat20BTC'
]
core2 = []

target_indicadores2 = [
    'adx30mBtc',
    'adx15mBtc',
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
]
# Remove do target_indicadores os itens que já estão em core
target_indicadores = [ind for ind in target_indicadores if ind not in core]

# ===========================
# Função para avaliar RMSE com KFold
# ===========================
def avaliar_rmse(model, X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    rmses = []
    for train_idx, test_idx in kf.split(X):
        model.fit(X.iloc[train_idx], y[train_idx])
        y_pred = model.predict(X.iloc[test_idx])
        rmse = np.sqrt(mean_squared_error(y[test_idx], y_pred))
        rmses.append(rmse)
    return np.mean(rmses)

# ===========================
# Processo de seleção do core
# ===========================
melhor_rmse = float("inf")
resultados = []


# ===========================
# Avaliação inicial do core puro (sem novos indicadores)
# ===========================
if (len(core) > 0):
    print('✅ Avaliando core inicial sem indicadores adicionais:', core)
    colunas_validas_core = [col for col in core if col in X_full.columns]
    X_core = X_full[colunas_validas_core].dropna()
    y_core = y[X_core.index]
    modelo = fc_modelo()
    melhor_rmse = avaliar_rmse(modelo, X_core, y_core)
    print(f'🔧 RMSE inicial do core: {melhor_rmse:.4f}')
else:
    melhor_rmse = 2

while TESTE_COM_INDICADORES and len(target_indicadores) > 0:
    print("\n🔍 Nova rodada de testes com core:", core)
    melhorias = []
    for indicador in target_indicadores:
        if indicador not in X_full.columns:
            print(f"⛔ Indicador {indicador} não existe no DataFrame. Pulando...")
            continue
        colunas_teste = core + [indicador]
        
        # Aplica dropna SOMENTE nas colunas usadas na rodada
        X_teste = X_full[colunas_teste].dropna()
        y_teste = y[X_teste.index]
        
        if len(X_teste) < N_SPLITS:
            print(f"⛔ Ignorado {indicador} (poucos dados após remoção de NaNs)")
            continue

        modelo = fc_modelo()
        rmse = avaliar_rmse(modelo, X_teste, y_teste)
        melhorias.append((indicador, rmse))
        print(f"Testando com {len(colunas_teste)} indicadores: {colunas_teste} -> RMSE = {rmse:.4f}")

    if not melhorias:
        print("⚠️ Nenhuma melhoria possível, encerrando...")
        break

    melhorias.sort(key=lambda x: x[1])
    melhor_indicador, novo_rmse = melhorias[0]

    if novo_rmse < melhor_rmse:
        core.append(melhor_indicador)
        target_indicadores.remove(melhor_indicador)
        melhor_rmse = novo_rmse
        # ================================
        # ♻️ Reciclagem do core até estabilizar
        # ================================
        core_atual = core.copy()
        while True:
            houve_melhora = False
            for ind in core_atual:
                if ind == indicador:  # não remover o recém-adicionado
                    continue
                core_teste = [i for i in core_atual if i != ind]
                colunas_validas = [col for col in core_teste if col in X_full.columns]
                if len(colunas_validas) < 1:
                    continue
                X_teste = X_full[colunas_validas].dropna()
                y_teste = y[X_teste.index]
                if len(X_teste) < N_SPLITS:
                    continue
                modelo = fc_modelo()
                rmse_teste = avaliar_rmse(modelo, X_teste, y_teste)
                if rmse_teste < melhor_rmse:
                    print(f'♻️ Indicador removido do core: {ind} → RMSE melhorado: {rmse_teste:.4f}')
                    core_atual = core_teste
                    if ind not in target_indicadores:
                        target_indicadores.append(ind)  # volta para ser testado futuramente
                    melhor_rmse = rmse_teste
                    houve_melhora = True
                    break  # reinicia reciclagem
            if not houve_melhora:
                break
        core = core_atual

        print(f"✔️  Indicador adicionado: {melhor_indicador} | Novo RMSE: {melhor_rmse:.4f}")
        resultados.append({"indicador": melhor_indicador, "rmse": melhor_rmse})
    else:
        print("✅ RMSE não melhorou com nenhum novo indicador. Processo encerrado.")
        break

# ===========================
# Salvamento dos resultados
# ===========================
os.makedirs("relatorios", exist_ok=True)
file_path = f"relatorios/corefinder_{timestamp()}.csv"
pd.DataFrame(resultados).to_csv(file_path, index=False)

print("\n🏁 Processo finalizado. Melhor conjunto de indicadores:")
print(core)
print(f"📄 Resultados salvos em: {file_path}")