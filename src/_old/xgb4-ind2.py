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
    'n_estimators': 50,
    'max_depth': 3,
    'learning_rate': 0.1,
    'verbosity': 0,
    'n_jobs': -1
}

# === 1. CARREGAR DADOS ===
json_path = os.path.join(os.path.dirname(__file__), "trades.json")
with open(json_path, "r", encoding="utf-8") as f:
    raw = json.load(f)

data = []
for item in raw["data"]:
    entrada = item.get("entrada", {})
    variacao = item.get("porcentagemVariacao", None)
    if entrada and variacao is not None:
        entrada["porcentagemVariacao"] = variacao
        data.append(entrada)

df = pd.DataFrame(data)
df = df.drop(columns=["timestamp"], errors="ignore")
df = df.loc[:, df.notna().any()]           # mantem colunas com ao menos 1 valor valido
df = df.loc[:, df.nunique() > 1]           # remove colunas constantes
df = df.dropna()                           # remove linhas com dados faltando

X = df.drop(columns=["porcentagemVariacao"])
y = df["porcentagemVariacao"]

# === 2. AVALIACAO COM TODOS OS INDICADORES ===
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
ranking_df.to_csv("ranking_individual.csv", index=False)

print("Top 10 melhores indicadores individuais:")
print(ranking_df.head(10))

# === 4. ELIMINACAO PROGRESSIVA DOS PIORES INDICADORES ===
print("\nIniciando eliminacao progressiva de indicadores...")
start_time = time.time()

features = list(X.columns)
features_backup = features.copy()  # backup do conjunto original de indicadores
eliminacao = []

while len(features) > 2:
    X_temp = X[features]
    y_pred = cross_val_predict(model, X_temp, y, cv=cv)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    print(f"Resultado com {len(features)} indicadores: RMSE = {rmse:.4f}")
    eliminacao.append({"num_features": len(features), "rmse": rmse, "features": features.copy()})

    print("  Testando remocao de cada indicador...")
    perdas = []
    for f in features:
        subset = [col for col in features if col != f]
        y_pred_subset = cross_val_predict(model, X[subset], y, cv=cv)
        rmse_subset = np.sqrt(mean_squared_error(y, y_pred_subset))
        perdas.append((f, rmse_subset))

    perdas.sort(key=lambda x: x[1])  # menor erro primeiro
    pior = perdas[0][0]
    features.remove(pior)

elim_df = pd.DataFrame(eliminacao)
elim_df.to_csv("elim_progressiva.csv", index=False)

# === 5. GRAFICO RESULTADOS ===
plt.figure(figsize=(10, 5))
plt.plot(elim_df["num_features"], elim_df["rmse"], marker='o')
plt.xlabel("Quantidade de indicadores")
plt.ylabel("RMSE")
plt.title("Eliminacao Progressiva de Indicadores")
plt.grid()
plt.tight_layout()
plt.savefig("grafico_eliminacao.png")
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
with open("melhores_indicadores.csv", "w") as f:
    f.write("feature\n")
    for feat in best_features:
        f.write(f"{feat}\n")

print("\nMelhores indicadores salvos em 'melhores_indicadores.csv'")
print("Consulte 'ranking_individual.csv' e 'elim_progressiva.csv' para mais detalhes.")