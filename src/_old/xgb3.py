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
    'entrada.rsi',
    'entrada.rsi3c',
    'entrada.rsi5c',
    'entrada.rsi7c',
    'entrada.adx',
    'entrada.adx3c',
    'entrada.adx5c',
    'entrada.adx7c',
    'entrada.atr',
    'entrada.atr3c',
    'entrada.atr5c',
    'entrada.atr7c',
    'entrada.roc',
    'entrada.roc3c',
    'entrada.roc5c',
    'entrada.roc7c',
    'entrada.vwap',
    'entrada.vwap3c',
    'entrada.vwap5c',
    'entrada.vwap7c',
    'entrada.volume',
    'entrada.volume3c',
    'entrada.volume5c',
    'entrada.volume7c',
    'entrada.obv',
    'entrada.obv3c',
    'entrada.obv5c',
    'entrada.obv7c',
    'entrada.pb',
    'entrada.pb3c',
    'entrada.pb5c',
    'entrada.pb7c',
    'entrada.bandwidth',
    'entrada.bandwidth3c',
    'entrada.bandwidth5c',
    'entrada.bandwidth7c',
    'entrada.macd',
    'entrada.macd3c',
    'entrada.macd5c',
    'entrada.macd7c',
    'entrada.histograma',
    'entrada.histograma3c',
    'entrada.histograma5c',
    'entrada.histograma7c',
    'entrada.signal',
    'entrada.signal3c',
    'entrada.signal5c',
    'entrada.signal7c',
    'entrada.mfi',
    'entrada.mfi3c',
    'entrada.mfi5c',
    'entrada.mfi7c',
    'entrada.estocasticoK',
    'entrada.estocasticoK3c',
    'entrada.estocasticoK5c',
    'entrada.estocasticoK7c',
    'entrada.estocasticoD',
    'entrada.estocasticoD3c',
    'entrada.estocasticoD5c',
    'entrada.estocasticoD7c',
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
    'entrada.emAlta',
    'entrada.emAlta5m',
    'entrada.emAlta15m',
    'entrada.emAlta30m',
    'entrada.emAltaBtc',
    'entrada.emAlta5mBtc',
    'entrada.emAlta15mBtc',
    'entrada.emAlta30mBtc',
    'entrada.adx30mBtc',
    'entrada.adx15mBtc',
    'entrada.mm20',
    'entrada.mm50',
    'entrada.lat10',
    'entrada.lat15',
    'entrada.lat20',
    'entrada.lat10BTC',
    'entrada.lat15BTC',
    'entrada.lat20BTC'
]

selected_indicators =  [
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
    #'entrada.estocasticoD7c'
    ]

selected_indicators =  [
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
    # 'entrada.histograma',
    # 'entrada.bandwidth3c',
    # 'entrada.signal',
    # 'entrada.roc',
    # 'entrada.vwap',
    # 'entrada.estocasticoK5c',
    # 'entrada.obv5c',
    # 'entrada.estocasticoD',
    # 'entrada.histograma3c',
    # 'entrada.estocasticoD3c',
    # 'entrada.pb5c',
    # 'entrada.rsi5c',
    # 'entrada.rsi3c',
    # 'entrada.pb3c',
    # 'entrada.obv3c',
    # 'entrada.mfi3c',
    # 'entrada.pb',
    # 'entrada.roc3c',
    # 'entrada.roc5c',
    # 'entrada.macd3c',
    # 'entrada.estocasticoK',
    # 'entrada.vwap3c'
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
print("## Top 50 Features")
print(fi_sorted.head(50))
# Exporta para CSV
df_csv = 'feature_importances.csv'
fi_sorted.to_csv(df_csv, index=False)
print(f"Importâncias exportadas em: {df_csv}")

# ---
# Cell 12: Salvar modelo simples
#model_path = 'xgb_simple_model.joblib'
#joblib.dump(xgb_model, model_path)
#print(f"Modelo salvo em: {model_path}")
