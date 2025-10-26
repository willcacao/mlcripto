# ## Jupyter Notebook: XGBoost Regressão de Trades com Seleção de Indicadores (Pipeline com CV e Tuning)

# ---
# Cell 1: Importar bibliotecas
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# Monkey-patch XGBRegressor para suportar cross_val_score e GridSearchCV
from sklearn.utils._tags import _safe_tags
xgb.XGBRegressor.__sklearn_tags__ = _safe_tags

# ---
# Cell 2: Carregar dados JSON
with open('trades.json', 'r', encoding='utf-8') as f:
    raw = json.load(f)

# ---
# Cell 3: Achatar JSON completo
trades = pd.json_normalize(
    raw['data'],
    sep='.'        # vai gerar colunas como 'entrada.rsi', 'entrada.adx', ...
)
#print(trades.head())
# Exibir colunas para conferência
print("Colunas disponíveis:", trades.columns.tolist())

# ---
# Cell 4: Seleção de indicadores e target
# Defina a coluna target
target_col = 'porcentagemVariacao'
# Lista de indicadores que queremos testar (edite conforme necessidade)
selected_indicators = [
    'entrada.rsi', 'entrada.adx', 'entrada.atr',
    'entrada.roc', 'entrada.vwap', 'entrada.obv',
    'entrada.mfi', 'entrada.macd'
]
# Verifica existência e filtra
available_indicators = [c for c in selected_indicators if c in trades.columns]
missing = set(selected_indicators) - set(available_indicators)
if missing:
    print(f"Indicadores faltantes e ignorados: {missing}")
# Monta DataFrame apenas com indicadores selecionados + target
df = trades[available_indicators + [target_col]].copy()
print(f"Shape após seleção: {df.shape}")
print("Colunas usadas:", df.columns.tolist())

# ---
# Cell 5: Remover colunas totalmente nulas e atualizar lista de indicadores
# Identifica colunas com TODOS valores NaN
all_null_cols = df.columns[df.isna().all()].tolist()
if all_null_cols:
    print(f"Colunas com todos valores NaN e removidas: {all_null_cols}")
    df.drop(columns=all_null_cols, inplace=True)
else:
    print("Nenhuma coluna totalmente nula encontrada.")
# Atualiza lista de indicadores após remoção de colunas
indicator_cols = [c for c in df.columns if c.startswith('entrada.')]
print(f"Indicadores após limpeza de colunas: {indicator_cols}")
print(f"Shape após remoção de colunas inválidas: {df.shape}")

# ---
# Cell 6: Conversão e limpeza de valores não numéricos
# Converte todas as colunas para numérico, coerção de erros
for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')
# Remove linhas com qualquer valor NaN (indicadores ou target)
# Mantém alinhamento entre indicadores e target
df_clean = df.dropna(axis=0, how='any').reset_index(drop=True)
print(f"Linhas antes da limpeza: {df.shape[0]}, após limpeza: {df_clean.shape[0]}")
print(f"Indicadores após limpeza de colunas: {indicator_cols}")

# ---
# Cell 7: Split treino/teste
X = df_clean[indicator_cols]
y = df_clean[target_col]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# ---
# Cell 8: Treinar XGBoost Regressor
xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    seed=42
)
xgb_model.fit(X_train, y_train);

# ---
# Cell 9: Avaliar desempenho
preds = xgb_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, preds))
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)
print(f"XGBoost → RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

# ---
# Cell 10: Validação Cruzada (5-Fold)
cv = KFold(n_splits=5, shuffle=True, random_state=42)
rmse_scores = []
for train_idx, val_idx in cv.split(X):
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
    model_cv = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
    model_cv.fit(X_tr, y_tr)
    preds_val = model_cv.predict(X_val)
    rmse_scores.append(np.sqrt(mean_squared_error(y_val, preds_val)))
print(f"Manual CV XGBoost → RMSE mean: {np.mean(rmse_scores):.4f}, std: {np.std(rmse_scores):.4f}")

# ---
# Cell 11: Hiperparâmetros com GridSearchCV
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3]
}
gs = GridSearchCV(
    xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
    param_grid, scoring='neg_mean_squared_error', cv=3, n_jobs=-1
)
gs.fit(X_train, y_train);
print(f"Melhores parâmetros XGBoost: {gs.best_params_}")

# ---
# Cell 12: Avaliação com melhores parâmetros
best_xgb = gs.best_estimator_
y_pred_best = best_xgb.predict(X_test)
rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
mae_best = mean_absolute_error(y_test, y_pred_best)
r2_best = r2_score(y_test, y_pred_best)
print(f"XGBoost (tuned) → RMSE: {rmse_best:.4f}, MAE: {mae_best:.4f}, R²: {r2_best:.4f}")

# ---
# Cell 13: Importância das features em tabela
fi = pd.DataFrame({'feature': available_indicators, 'importance': best_xgb.feature_importances_})
fi_sorted = fi.sort_values('importance', ascending=False).reset_index(drop=True)
print("## Top Features XGBoost Tuned")
print(fi_sorted.head(20))
fi_sorted
