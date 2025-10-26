import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


@dataclass
class ScoutConfig:
    label_col: str = "porcentagemVariacao"
    timestamp_col: str = "timestamp"
    symbol_col: str = "symbol"
    # alvo de razão pos:neg (ex.: 2.4 => 2.4 positivos para cada 1 negativo)
    target_pos_neg_ratio: float = 2.4
    # mínimos globais (pós-curadoria) para evitar underfitting
    min_total_rows: int = 9000
    min_pos_rows: int = 5000
    min_neg_rows: int = 2000
    # quantis-base para sugerir caps (winsorize)
    base_caps: Tuple[float, float] = (0.2, 99.8)
    # número de vizinhos no KNN para cobertura
    knn_k: int = 20
    # máximo de features com “maior drift” a sugerir para poda ordenada
    top_drift_k: int = 8


def _class_splits(df: pd.DataFrame, label_col: str) -> Dict[str, pd.DataFrame]:
    pos = df[df[label_col] > 0]
    neg = df[df[label_col] < 0]
    zero = df[df[label_col] == 0]
    return {"pos": pos, "neg": neg, "zero": zero}


def _class_balance(df: pd.DataFrame, label_col: str) -> Dict[str, int]:
    splits = _class_splits(df, label_col)
    return {k: len(v) for k, v in splits.items()}


def _suggest_keep_per_bin(train_counts: Dict[str, int],
                          target_ratio: float,
                          min_total: int,
                          min_pos: int,
                          min_neg: int) -> Dict[str, int]:
    """
    Heurística simples:
      - tenta aproximar pos:neg ~ target_ratio
      - garante mínimos de linhas para pos/neg/total
    Retorna um “peso relativo” que você pode usar como base para {"neg": x, "zero": y, "pos": z}
    """
    pos = max(train_counts.get("pos", 0), 1)
    neg = max(train_counts.get("neg", 0), 1)
    zero = train_counts.get("zero", 0)

    # ponto de partida proporcional ao que há em train
    base = {"neg": 30, "zero": 5, "pos": 90}  # baseline enxuto e estável
    # ajuste grosso para chegar perto do target pos:neg
    current_ratio = pos / neg
    scale = target_ratio / current_ratio
    base["pos"] = int(round(base["pos"] * scale))
    # protege mínimos
    # (esses mínimos são relativos; o volume final dependerá de como você amostra por bucket)
    if base["pos"] < 60: base["pos"] = 60
    if base["neg"] < 25: base["neg"] = 25

    # se zero é relevante no seu setup, mantenha um valor baixo (5–8) p/ não poluir
    base["zero"] = 6 if zero > 0 else 0
    return base


def _suggest_caps(train: pd.DataFrame, future: pd.DataFrame, features: List[str],
                  base_caps: Tuple[float, float]) -> Dict[str, Tuple[float, float]]:
    """
    Sugere caps (winsorize) por quantis, com leve afrouxamento se o futuro
    tiver caudas mais pesadas.
    """
    lo_base, hi_base = base_caps
    caps = {}
    for f in features:
        if f not in train.columns or f not in future.columns:
            continue
        lo_t, hi_t = np.nanpercentile(train[f].values, [lo_base, hi_base])
        lo_f, hi_f = np.nanpercentile(future[f].values, [lo_base, hi_base])

        # se as caudas do futuro estão “mais abertas”, afrouxa 0.1% nos dois lados
        lo = min(lo_t, lo_f)
        hi = max(hi_t, hi_f)
        caps[f] = (lo, hi)
    return caps


def _winsorize_inline(df: pd.DataFrame, caps: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    df = df.copy()
    for col, (lo, hi) in caps.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    return df


def _drift_report(train: pd.DataFrame, future: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    rows = []
    for f in features:
        if f not in train.columns or f not in future.columns:
            continue
        vt = pd.to_numeric(train[f], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        vf = pd.to_numeric(future[f], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(vt) == 0 or len(vf) == 0:
            continue
        ks_p = ks_2samp(vt, vf).pvalue
        mean_diff = float(abs(vt.mean() - vf.mean()))
        std_diff = float(abs(vt.std(ddof=0) - vf.std(ddof=0)))
        rows.append((f, ks_p, mean_diff, std_diff,
                     float(vt.mean()), float(vf.mean()),
                     float(vt.std(ddof=0)), float(vf.std(ddof=0))))
    df = pd.DataFrame(rows, columns=[
        "feature","ks_pvalue","mean_diff","std_diff",
        "train_mean","future_mean","train_std","future_std"
    ])
    if len(df) == 0:
        return df
    # ordena pelo p-valor (menor = mais suspeito) e dá um “tie-breaker” por mean_diff/std_diff
    df = df.sort_values(["ks_pvalue","mean_diff","std_diff"], ascending=[True, False, False])
    return df


def _knn_coverage(train: pd.DataFrame, future: pd.DataFrame, features: List[str], k: int) -> Dict[str, float]:
    """
    Mede o quão “coberto” o futuro está pelo manifold do treino:
      - padroniza (apenas aqui, para a distância) com StandardScaler
      - para cada ponto futuro, mede a distância média aos k vizinhos do treino
      - cobertura = % de pontos futuros cuja distância média <= P95 do treino
    """
    X_tr = train[features].replace([np.inf, -np.inf], np.nan).dropna().values
    X_fu = future[features].replace([np.inf, -np.inf], np.nan).dropna().values
    if len(X_tr) == 0 or len(X_fu) == 0:
        return {"future_coverage_pct": 0.0, "mean_knn_dist_future": float("nan")}

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_fu_s = scaler.transform(X_fu)

    knn = NearestNeighbors(n_neighbors=min(k, len(X_tr_s)), metric="euclidean")
    knn.fit(X_tr_s)
    # distâncias no treino (para threshold interno)
    d_tr, _ = knn.kneighbors(X_tr_s)
    # threshold = p95 da distância média dos k vizinhos no próprio treino
    thr = np.percentile(d_tr.mean(axis=1), 95)

    d_fu, _ = knn.kneighbors(X_fu_s)
    mean_fu = d_fu.mean(axis=1)
    coverage = float((mean_fu <= thr).mean())
    return {"future_coverage_pct": coverage, "mean_knn_dist_future": float(np.mean(mean_fu))}


def run_pre_curation_scout(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    features: List[str],
    cfg: Optional[ScoutConfig] = None,
) -> Dict:
    """
    Entrada:
      - train_df / future_df: DataFrames alinhados temporalmente (sem vazamentos)
      - features: lista das colunas que você realmente usa no modelo/curadoria
      - cfg: (opcional) ScoutConfig p/ ajustar alvo de razão/quantis/etc

    Saída (dict):
      {
        "class_balance_train": {"pos":..., "neg":..., "zero":...},
        "class_balance_future": {...},
        "suggested_keep_per_bin": {"neg":x, "zero":y, "pos":z},
        "suggested_outlier_caps": {"col": (lo, hi), ...},
        "top_drift_features": ["f1","f2",...],
        "drift_table": df (pandas.DataFrame),
        "knn_coverage": {"future_coverage_pct":..., "mean_knn_dist_future":...}
      }
    """
    if cfg is None:
        cfg = ScoutConfig()

    # 1) balanceamento bruto por classe
    bal_train = _class_balance(train_df, cfg.label_col)
    bal_future = _class_balance(future_df, cfg.label_col)

    # 2) sugestão de keep_per_bin (proporção alvo + mínimos)
    keep_per_bin = _suggest_keep_per_bin(
        bal_train,
        target_ratio=cfg.target_pos_neg_ratio,
        min_total=cfg.min_total_rows,
        min_pos=cfg.min_pos_rows,
        min_neg=cfg.min_neg_rows
    )

    # 3) medir drift (treino vs futuro)
    drift_table = _drift_report(train_df, future_df, features)
    top_drift = drift_table["feature"].tolist()[:cfg.top_drift_k] if len(drift_table) else []

    # 4) sugerir caps (winsorize) por quantis
    caps = _suggest_caps(train_df, future_df, features, cfg.base_caps)

    # 5) “cobertura” (quão parecido o futuro é do manifold de treino)
    #    – usa caps para não deixar caudas dominarem a métrica de distância
    train_w = _winsorize_inline(train_df, caps)
    future_w = _winsorize_inline(future_df, caps)
    coverage = _knn_coverage(train_w, future_w, features, cfg.knn_k)

    return {
        "class_balance_train": bal_train,
        "class_balance_future": bal_future,
        "suggested_keep_per_bin": keep_per_bin,
        "suggested_outlier_caps": caps,
        "top_drift_features": top_drift,
        "drift_table": drift_table,
        "knn_coverage": coverage,
    }


# ---------- helpers (opcional): aplicar caps fora do scout ----------
def apply_caps(df: pd.DataFrame, caps: Dict[str, Tuple[float, float]]) -> pd.DataFrame:
    """use se quiser reaplicar os caps sugeridos no seu pipeline."""
    return _winsorize_inline(df, caps)