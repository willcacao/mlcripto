# ## Jupyter Notebook: XGBoost Regressão de Trades com Seleção de Indicadores

# ---
# Cell 1: Importar bibliotecas
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# ---
# Cell 2: Carregar dados JSON
with open('trades.json', 'r', encoding='utf-8') as f:
    raw = json.load(f)

# ---
# Cell 3: Achatar JSON completo
trades = pd.json_normalize(raw['data'], sep='.')
print("Colunas após json_normalize:", trades.columns.tolist())

# ---
# Cell 4: Seleção de indicadores e target
# Defina a coluna target
target_col = 'porcentagemVariacao'
# Lista de indicadores para testar (edite esta lista manualmente)
selected_indicators = [
    'entrada.force30m9',
    'entrada.atr5c',
    'entrada.rsi5c',
    'entrada.force15m20',
    'entrada.atr3c',
    'entrada.force30m9Btc',
    'entrada.roc',
    'entrada.force30m20',
    'entrada.mfi',
    'entrada.force5m9',
    'entrada.signal',
    'entrada.force15mBtc',
    'entrada.atr',
    'entrada.force5m9Btc',
    'entrada.bandwidth',
    'entrada.histograma7c',
    'entrada.signal7c',
    'entrada.lat10BTC',
    'entrada.adx',
    'entrada.pb',
    'entrada.estocasticoD',
    'entrada.mm50',
    'entrada.force5mBtc'
]
# Filtra apenas indicadores disponíveis
available_indicators = [c for c in selected_indicators if c in trades.columns]
missing = set(selected_indicators) - set(available_indicators)
if missing:
    print(f"Indicadores faltantes e ignorados: {missing}")
# Monta DataFrame só com indicadores selecionados + target
df = trades[available_indicators + [target_col]].copy()
print(f"Shape após seleção de colunas: {df.shape}")
print("Indicadores usados:", available_indicators)

# ---
# Cell 5: Remover colunas de indicadores totalmente nulas
all_null_cols = [c for c in available_indicators if df[c].isna().all()]
if all_null_cols:
    print(f"Removendo colunas sem dados: {all_null_cols}")
    df.drop(columns=all_null_cols, inplace=True)
    available_indicators = [c for c in available_indicators if c not in all_null_cols]
print(f"Indicadores finais: {available_indicators}")

# ---
# Cell 6: Conversão e limpeza de valores inválidos
# Converte para numérico e coerção de erros em indicadores e target
for col in available_indicators + [target_col]:
    df[col] = pd.to_numeric(df[col], errors='coerce')
# Remove linhas com NaN apenas nas colunas usadas
df_clean = df.dropna(subset=available_indicators + [target_col]).reset_index(drop=True)
print(f"Linhas antes da limpeza: {df.shape[0]}, após limpeza: {df_clean.shape[0]}")

# ---
# Cell 7: Split treino/teste
X = df_clean[available_indicators]
y = df_clean[target_col]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

# ---
# Cell 8: Treinamento inicial XGBoost com sample weights
# Calcula pesos de amostra para lidar com desbalanceamento win/loss
is_win = (y_train > 0).astype(int)
n_win = is_win.sum()
n_loss = len(is_win) - n_win
weight_win = n_loss / len(is_win)
weight_loss = n_win / len(is_win)
sample_weights = np.where(is_win == 1, weight_win, weight_loss)

xgb_model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=100,
    random_state=42
)
xgb_model.fit(X_train, y_train, sample_weight=sample_weights)
print("👉 Treinamento inicial com sample weights concluído.")
# ---
# Cell 9: Avaliação inicial
y_pred = xgb_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"XGBoost (inicial) → RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

# ---
# Cell 10: Validação Cruzada manual (5-Fold)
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
# Cell 11: Grid Search manual de hiperparâmetros
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.3]
}
best_score = float('inf')
best_params = None
for n in param_grid['n_estimators']:
    for d in param_grid['max_depth']:
        for lr in param_grid['learning_rate']:
            scores = []
            for train_idx, val_idx in cv.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
                model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=n, max_depth=d, learning_rate=lr, random_state=42)
                model.fit(X_tr, y_tr)
                pred = model.predict(X_val)
                scores.append(np.sqrt(mean_squared_error(y_val, pred)))
            mean_rmse = np.mean(scores)
            if mean_rmse < best_score:
                best_score = mean_rmse
                best_params = {'n_estimators': n, 'max_depth': d, 'learning_rate': lr}
print(f"Melhores parâmetros: {best_params}, RMSE CV: {best_score:.4f}")

# ---
# Cell 12: Avaliação com melhores parâmetros
best_xgb = xgb.XGBRegressor(objective='reg:squarederror', **best_params, random_state=42)
best_xgb.fit(X_train, y_train)
y_pred_best = best_xgb.predict(X_test)
rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
mae_best = mean_absolute_error(y_test, y_pred_best)
r2_best = r2_score(y_test, y_pred_best)
print(f"XGBoost (tuned) → RMSE: {rmse_best:.4f}, MAE: {mae_best:.4f}, R²: {r2_best:.4f}")

# ---
# Cell 13: Importância das features em tabela
fi = pd.DataFrame({'feature': available_indicators, 'importance': best_xgb.feature_importances_})
fi_sorted = fi.sort_values('importance', ascending=False).reset_index(drop=True)
print("## Top 20 Features XGBoost Tuned")
print(fi_sorted.head(20))

# ---
# Cell 14: Exportar importâncias para CSV
csv_path = 'feature_importances.csv'
fi_sorted.to_csv(csv_path, index=False)
print(f"Tabela completa de importâncias exportada para {csv_path}")

# ---
# Cell 16: Classificação Win/Loss
# Criação do alvo binário e cálculo de pesos
from sklearn.metrics import classification_report, roc_auc_score

y_class_train = (y_train > 0).astype(int)
n_win = y_class_train.sum()
n_loss = len(y_class_train) - n_win
scale_pos_weight = n_loss / n_win

clf = XGBClassifier(
    objective='binary:logistic',
    scale_pos_weight=scale_pos_weight,
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)
clf.fit(X_train, y_class_train)
print("👉 Classificador XGBClassifier treinado (Win vs Loss).")

# Avaliação do classificador
y_class_test = (y_test > 0).astype(int)
y_pred_class = clf.predict(X_test)
print(classification_report(y_class_test, y_pred_class))
print("ROC-AUC:", roc_auc_score(y_class_test, clf.predict_proba(X_test)[:,1]))

# ---
# Cell 17: Regressão nas Trades Win Detectadas
win_idx_train = clf.predict(X_train) == 1

reg = xgb.XGBRegressor(
    objective='reg:squarederror',
    random_state=42
)
reg.fit(X_train[win_idx_train], y_train[win_idx_train])
print("👉 Regressor XGBRegressor treinado apenas nas trades win.")

# ---
# Cell 18: Pipeline de Previsão (Classificação + Regressão)
y_pred_pipe = np.zeros(len(X_test), dtype=float)
win_idx_test = clf.predict(X_test) == 1
y_pred_pipe[win_idx_test] = reg.predict(X_test[win_idx_test])

rmse_pipe = np.sqrt(mean_squared_error(y_test, y_pred_pipe))
mae_pipe = mean_absolute_error(y_test, y_pred_pipe)
r2_pipe = r2_score(y_test, y_pred_pipe)
print(f"Pipeline Classificação+Regressão → RMSE: {rmse_pipe:.4f}, MAE: {mae_pipe:.4f}, R²: {r2_pipe:.4f}")
