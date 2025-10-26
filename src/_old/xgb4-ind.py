import json
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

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
import os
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
df = df.loc[:, df.notna().any()]           # mantém colunas com ao menos 1 valor válido
df = df.loc[:, df.nunique() > 1]           # remove colunas constantes
df = df.dropna()                           # remove linhas (trades) com dados faltando

X = df.drop(columns=["porcentagemVariacao"])
y = df["porcentagemVariacao"]

# === 2. AVALIACAO COM TODOS OS INDICADORES ===
cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
model = XGBRegressor(**XGB_PARAMS)
y_pred_all = cross_val_predict(model, X, y, cv=cv)
#baseline_rmse = mean_squared_error(y, y_pred_all, squared=False)
baseline_rmse = baseline_rmse = np.sqrt(mean_squared_error(y, y_pred_all))
print(f"Baseline RMSE (todos os indicadores): {baseline_rmse:.4f}\n")

# === 3. RANKING INDIVIDUAL DOS INDICADORES ===
resultados = []
for col in X.columns:
    y_pred = cross_val_predict(model, X[[col]], y, cv=cv)
    #rmse = mean_squared_error(y, y_pred, squared=False)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    resultados.append({"feature": col, "rmse_mean": rmse})

ranking_df = pd.DataFrame(resultados).sort_values(by="rmse_mean")
ranking_df.to_csv("ranking_individual.csv", index=False)

print("Top 10 melhores indicadores individuais:")
print(ranking_df.head(10))

# === 4. ELIMINACAO PROGRESSIVA DOS PIORES INDICADORES ===
features = list(X.columns)
features_backup = features.copy()  # backup do conjunto original de indicadores
eliminacao = []

while len(features) > 2:
    X_temp = X[features]
    y_pred = cross_val_predict(model, X_temp, y, cv=cv)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    eliminacao.append({"num_features": len(features), "rmse": rmse, "features": features.copy()})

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
plt.figure(figsize=(10,5))
plt.plot(elim_df["num_features"], elim_df["rmse"], marker='o')
plt.xlabel("Quantidade de indicadores")
plt.ylabel("RMSE")
plt.title("Eliminação Progressiva de Indicadores")
plt.grid()
plt.tight_layout()
plt.savefig("grafico_eliminacao.png")
plt.show()

# === 6. SUGESTAO FINAL ===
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
print("\nConsulte 'ranking_individual.csv' e 'elim_progressiva.csv' para mais detalhes.")
