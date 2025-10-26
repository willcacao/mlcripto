# ## Jupyter Notebook: XGBoost Regressão de Trades – Modelo Simples com K-Fold CV

# ---
# Cell 1: Importar bibliotecas
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib

# ---
# Cell 2: Carregar dados JSON
with open('trades.json', 'r', encoding='utf-8') as f:
    raw = json.load(f)

# ---
# Cell 3: Achatar JSON completo
trades = pd.json_normalize(raw['data'], sep='.')

# ---
# Cell 4: Seleção de indicadores e target
# Defina a coluna target
target_col = 'porcentagemVariacao'
# Lista de indicadores a usar (edite manualmente)
selected_indicators = [
    'entrada.rsi', 'entrada.adx', 'entrada.atr',
    'entrada.roc5c', 'entrada.vwap', 'entrada.obv',
    'entrada.mfi', 'entrada.macd'
]
# Filtra indicadores existentes
available_indicators = [c for c in selected_indicators if c in trades.columns]
# Monta DataFrame só com indicadores + target
df = trades[available_indicators + [target_col]].copy()

# ---
# Cell 5: Remoção de colunas nulas
null_cols = df.columns[df.isna().all()].tolist()
if null_cols:
    df.drop(columns=null_cols, inplace=True)
    available_indicators = [c for c in available_indicators if c not in null_cols]

# ---
# Cell 6: Conversão e limpeza de valores inválidos
for col in available_indicators + [target_col]:
    df[col] = pd.to_numeric(df[col], errors='coerce')
# Remove linhas com NaN nas colunas usadas
df_clean = df.dropna(subset=available_indicators + [target_col]).reset_index(drop=True)

# ---
# Cell 7: Split treino/teste
X = df_clean[available_indicators]
y = df_clean[target_col]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---
# Cell 8: Treinar XGBoost Regressor (tuned)
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=50,
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)
xgb_model.fit(X_train, y_train)

# ---
# Cell 9: Avaliação do modelo no conjunto de teste
y_pred = xgb_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"XGBoost Tuned → RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

# ---
# Cell 10: Validação Cruzada K-Fold (5 folds)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
rmse_scores = []
for train_idx, val_idx in cv.split(X):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    model_cv = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )
    model_cv.fit(X_tr, y_tr)
    preds = model_cv.predict(X_val)
    rmse_scores.append(np.sqrt(mean_squared_error(y_val, preds)))
print(f"K-Fold CV → RMSE mean: {np.mean(rmse_scores):.4f}, std: {np.std(rmse_scores):.4f}")

# ---
# Cell 11: Importância das features em tabela e exportação
fi = pd.DataFrame({
    'feature': available_indicators,
    'importance': xgb_model.feature_importances_
})
fi_sorted = fi.sort_values('importance', ascending=False).reset_index(drop=True)
print("## Top 20 Features")
print(fi_sorted.head(20))
# Exporta para CSV
df_csv = 'feature_importances.csv'
fi_sorted.to_csv(df_csv, index=False)
print(f"Importâncias exportadas em: {df_csv}")

# ---
# Cell 12: Salvar modelo simples
model_path = 'xgb_simple_model.joblib'
joblib.dump(xgb_model, model_path)
print(f"Modelo salvo em: {model_path}")
