import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error

# === CONFIGURACOES ===
N_SPLITS = 5
RANDOM_STATE = 42
XGB_PARAMS = {
    'n_estimators': 100,
    'max_depth': 3,
    'learning_rate': 0.1,
    'verbosity': 0,
    'n_jobs': -1
}

# === 1. CARREGAR DADOS ===
json_path = os.path.join(os.path.dirname(__file__), "trades.json")
with open(json_path, "r", encoding="utf-8") as f:
    raw = json.load(f)

features_manual = [
    #'entrada.emAlta',
    'entrada.emAlta5m',
    'entrada.emAlta15m',
    'entrada.emAlta30m',
    #'entrada.emAltaBtc',
    'entrada.emAlta5mBtc',
    'entrada.emAlta15mBtc',
    'entrada.emAlta30mBtc',
    'entrada.lat10',
    'entrada.lat15',
    'entrada.lat20',
    'entrada.lat10BTC',
    'entrada.lat15BTC',
    'entrada.lat20BTC',
    'entrada.mm20',
    'entrada.mm50',
    'entrada.adx15mBtc',
    'entrada.adx30mBtc',
    'entrada.force5m20',
    'entrada.force15m20',
    'entrada.force30m20',
    'entrada.force5m9',
    'entrada.force15m9',
    'entrada.force30m9',
    'entrada.force5mBtc',
    'entrada.force15mBtc',
    'entrada.force30mBtc',
    'entrada.force5m9Btc',
    'entrada.force15m9Btc',
    'entrada.force30m9Btc',
]
#indicadores master
features_manual = [
    'entrada.rsi',
    'entrada.rsi3c',
    #'entrada.rsi5c',
    #'entrada.rsi7c',
    'entrada.adx',
    'entrada.adx3c',
    #'entrada.adx5c',
    #'entrada.adx7c',
    'entrada.atr',
    'entrada.atr3c',
    #'entrada.atr5c',
    #'entrada.atr7c',
    'entrada.roc',
    'entrada.roc3c',
    #'entrada.roc5c',
    #'entrada.roc7c',
    'entrada.vwap',
    'entrada.vwap3c',
    #'entrada.vwap5c',
    #'entrada.vwap7c',
    'entrada.volume',
    'entrada.volume3c',
    #'entrada.volume5c',
    #'entrada.volume7c',
    'entrada.obv',
    'entrada.obv3c',
    #'entrada.obv5c',
    #'entrada.obv7c',
    'entrada.pb',
    'entrada.pb3c',
    #'entrada.pb5c',
    #'entrada.pb7c',
    'entrada.bandwidth',
    'entrada.bandwidth3c',
    #'entrada.bandwidth5c',
    #'entrada.bandwidth7c',
    'entrada.macd',
    'entrada.macd3c',
    #'entrada.macd5c',
    #'entrada.macd7c',
    'entrada.histograma',
    'entrada.histograma3c',
    #'entrada.histograma5c',
    #'entrada.histograma7c',
    'entrada.signal',
    'entrada.signal3c',
    #'entrada.signal5c',
    #'entrada.signal7c',
    'entrada.mfi',
    'entrada.mfi3c',
    #'entrada.mfi5c',
    #'entrada.mfi7c',
]
features_manual2 =  ['entrada.adx', 'entrada.adx3c', 'entrada.atr3c', 'entrada.roc', 'entrada.obv', 'entrada.pb3c', 'entrada.mfi', 'entrada.mfi3c', 'entrada.rsi']

features_manual = [
    'entrada.rsi',
    'entrada.rsi3c',
    'entrada.rsi5c',
    #'entrada.rsi7c',
    'entrada.adx',
    'entrada.adx3c',
    'entrada.adx5c',
    #'entrada.adx7c',
    'entrada.atr',
    'entrada.atr3c',
    'entrada.atr5c',
    #'entrada.atr7c',
    'entrada.roc',
    'entrada.roc3c',
    'entrada.roc5c',
    #'entrada.roc7c',
    'entrada.vwap',
    'entrada.vwap3c',
    'entrada.vwap5c',
    #'entrada.vwap7c',
    #'entrada.volume',
    #'entrada.volume3c',
    #'entrada.volume5c',
    #'entrada.volume7c',
    'entrada.obv',
    'entrada.obv3c',
    'entrada.obv5c',
    #'entrada.obv7c',
    'entrada.pb',
    'entrada.pb3c',
    'entrada.pb5c',
    #'entrada.pb7c',
    'entrada.bandwidth',
    'entrada.bandwidth3c',
    'entrada.bandwidth5c',
    #'entrada.bandwidth7c',
    'entrada.macd',
    'entrada.macd3c',
    'entrada.macd5c',
    #'entrada.macd7c',
    'entrada.histograma',
    'entrada.histograma3c',
    'entrada.histograma5c',
    #'entrada.histograma7c',
    'entrada.signal',
    'entrada.signal3c',
    'entrada.signal5c',
    #'entrada.signal7c',
    'entrada.mfi',
    'entrada.mfi3c',
    'entrada.mfi5c',
    #'entrada.mfi7c',
    'entrada.estocasticoK',
    'entrada.estocasticoK3c',
    'entrada.estocasticoK5c',
    #'entrada.estocasticoK7c',
    'entrada.estocasticoD',
    'entrada.estocasticoD3c',
    'entrada.estocasticoD5c',
    #'entrada.estocasticoD7c',
    'entrada.force5m20',
    'entrada.force15m20',
    'entrada.force30m20',
    'entrada.force5m9',
    'entrada.force15m9',
    'entrada.force30m9',
    # 'entrada.force5mBtc',
    # 'entrada.force15mBtc',
    # 'entrada.force30mBtc',
    # 'entrada.force5m9Btc',
    # 'entrada.force15m9Btc',
    # 'entrada.force30m9Btc',
    ]

features_manual =[
    'entrada.obv',
    'entrada.vwap5c',
    'entrada.bandwidth5c',
    'entrada.adx',
    'entrada.adx3c',
    'entrada.adx5c',
    'entrada.signal3c',
    'entrada.macd5c',
    'entrada.estocasticoK3c',
    'entrada.atr5c',
    'entrada.atr',
    'entrada.mfi',
    'entrada.rsi',
    'entrada.estocasticoD5c',
    'entrada.atr3c',
    'entrada.signal5c',
    'entrada.mfi5c',
    'entrada.bandwidth',
    'entrada.macd',
    'entrada.histograma5c',
    'entrada.histograma',
    'entrada.bandwidth3c',
    'entrada.signal',
    'entrada.roc',
    'entrada.vwap',
    'entrada.estocasticoK5c',
    'entrada.obv5c',
    'entrada.estocasticoD',
    'entrada.histograma3c',
    'entrada.estocasticoD3c',
    'entrada.pb5c',
    'entrada.rsi5c',
    'entrada.rsi3c',
    'entrada.pb3c',
    'entrada.obv3c',
    'entrada.mfi3c',
    'entrada.pb',
    'entrada.roc3c',
    'entrada.roc5c',
    'entrada.macd3c',
    'entrada.estocasticoK',
    'entrada.vwap3c',
    'entrada.force5mBtc',
    'entrada.force15mBtc',
    'entrada.force30mBtc',
    'entrada.force5m9Btc',
    'entrada.force15m9Btc',
    'entrada.force30m9Btc',
]

core = ['entrada.vwap5c', 'entrada.force5m9Btc', 'entrada.force30m9Btc', 'entrada.signal5c', 'entrada.force15mBtc', 'entrada.atr5c', 'entrada.obv7c', 'entrada.volume', 'entrada.adx7c', 'entrada.force5mBtc', 'entrada.estocasticoD7c']
core = ['entrada.vwap7c', 'entrada.adx30mBtc', 'entrada.force15mBtc', 'entrada.force5mBtc', 'entrada.rsi7c', 'entrada.force5m20', 'entrada.force15m9Btc']
core = ['entrada.vwap7c', 'entrada.adx30mBtc', 'entrada.force5m9Btc', 'entrada.force5m9', 'entrada.adx', 'entrada.estocasticoD3c', 'entrada.obv5c', 'entrada.force15m9Btc']
features_manual = core

data = []
for item in raw["data"]:
    entrada = item.get("entrada", {})
    variacao = item.get("porcentagemVariacao", None)
    if entrada and variacao is not None:
        row = {f.split(".")[1]: entrada.get(f.split(".")[1], None) for f in features_manual}
        row["porcentagemVariacao"] = variacao
        data.append(row)

df = pd.DataFrame(data)
df = df.drop(columns=["timestamp"], errors="ignore")
df = df.loc[:, df.notna().any()]
df = df.loc[:, df.nunique() > 1]
df = df.dropna()

X = df.drop(columns=["porcentagemVariacao"])
y = df["porcentagemVariacao"]

# === 2. AVALIACAO COM TODOS OS INDICADORES ===

# Criar pasta de relatorios com timestamp
from datetime import datetime
relatorio_dir = os.path.join(os.path.dirname(__file__), "relatorios")
os.makedirs(relatorio_dir, exist_ok=True)
timestamp = datetime.now().strftime("%d_%m_%y-%H-%M")
cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
model = XGBRegressor(**XGB_PARAMS)
y_pred_all = cross_val_predict(model, X, y, cv=cv)
baseline_rmse = np.sqrt(mean_squared_error(y, y_pred_all))
print(f"Baseline RMSE (todos os indicadores): {baseline_rmse:.4f}\n")

# === 3. RANKING INDIVIDUAL DOS INDICADORES ===
resultados = []
for idx, col in enumerate(X.columns):
    print(f"Testando indicador individual {idx+1}/{len(X.columns)}: {col}")
    y_pred = cross_val_predict(model, X[[col]], y, cv=cv)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    resultados.append({"feature": col, "rmse_mean": rmse})

ranking_df = pd.DataFrame(resultados).sort_values(by="rmse_mean")
ranking_path = os.path.join(relatorio_dir, f"{timestamp}_ranking_individual.csv")
ranking_df.to_csv(ranking_path, index=False)

print("Top 10 melhores indicadores individuais:")
print(ranking_df.head(10))

# === 4. ELIMINACAO PROGRESSIVA DOS PIORES INDICADORES ===
print("\nIniciando eliminacao progressiva de indicadores...")
start_time = time.time()

features = list(X.columns)
features_backup = features.copy()
eliminacao = []

while len(features) > 2:
    X_temp = X[features]
    y_pred = cross_val_predict(model, X_temp, y, cv=cv)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    print(f"Resultado com {len(features)} indicadores: RMSE = {rmse:.4f}")
    eliminacao.append({"num_features": len(features), "rmse": rmse, "features": features.copy()})

    print("  Testando remocao de cada indicador...")
    count_total = len(features)
    perdas = []
    for idx, f in enumerate(features):
        print(f"    [{idx+1}/{count_total}] testando remocao: {f}...", end=' ')
        subset = [col for col in features if col != f]
        y_pred_subset = cross_val_predict(model, X[subset], y, cv=cv)
        rmse_subset = np.sqrt(mean_squared_error(y, y_pred_subset))
        print(f"RMSE: {rmse_subset:.4f}")
        perdas.append((f, rmse_subset))

    perdas.sort(key=lambda x: x[1])
    pior = perdas[0][0]
    features.remove(pior)

elim_df = pd.DataFrame(eliminacao)
elim_df_order = pd.DataFrame(eliminacao).sort_values(by="rmse")
elim_path = os.path.join(relatorio_dir, f"{timestamp}_elim_progressiva.csv")
elim_df_order.to_csv(elim_path, index=False)

# === 5. GRAFICO RESULTADOS ===
plt.figure(figsize=(10, 5))
plt.plot(elim_df["num_features"], elim_df["rmse"], marker='o')
plt.xlabel("Quantidade de indicadores")
plt.ylabel("RMSE")
plt.title("Eliminacao Progressiva de Indicadores")
plt.grid()
plt.tight_layout()
grafico_path = os.path.join(relatorio_dir, f"{timestamp}_grafico_eliminacao.png")
plt.savefig(grafico_path)
plt.show()

# === 6. SUGESTAO FINAL ===
total_time = time.time() - start_time
print(f"\nTempo total para eliminacao progressiva: {total_time:.2f} segundos")

best_idx = elim_df["rmse"].idxmin()
best_n = int(elim_df.iloc[best_idx]["num_features"])
best_rmse = elim_df.iloc[best_idx]["rmse"]
best_features = elim_df.iloc[best_idx]["features"]

print(f"\nMelhor resultado com {best_n} indicadores: RMSE = {best_rmse:.4f}")

# === 7. SALVAR MELHORES INDICADORES ===
melhores_path = os.path.join(relatorio_dir, f"{timestamp}_melhores_indicadores.csv")
with open(melhores_path, "w") as f:
    f.write("feature\n")
    for feat in best_features:
        f.write(f"{feat}\n")

print(f"\nMelhores indicadores salvos em: {melhores_path}")
print(f"Consulte:\n  - {ranking_path}\n  - {elim_path}\n  - {grafico_path}")
