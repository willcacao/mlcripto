cols_core = ["vwap7c","adx","rsi5c", ...]  # seu core final
X = X_full[cols_core].dropna()
y = y.loc[X.index]

# split temporal simples
cut0 = int(len(X)*0.7)
cut1 = int(len(X)*0.85)
X_tr, y_tr = X.iloc[:cut0].values, y[:cut0]
X_val, y_val = X.iloc[cut0:cut1].values, y[cut0:cut1]
X_te,  y_te  = X.iloc[cut1:].values,  y[cut1:]

bst = treinar_booster(X_tr, y_tr, X_val, y_val)
bst.save_model("model_core.json")  # ← exporta o booster
# salve também metadados:
meta = {
  "features": cols_core,
  "select_by": "score",
  "W_topk": 1.0,
  "topk_frac": 0.20,
  "timeframe": "5m"
}
import json; json.dump(meta, open("model_core.meta.json","w"))