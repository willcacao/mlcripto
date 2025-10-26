#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-Curation Scout
------------------
Ferramenta de diagnóstico para orientar a curadoria (Stage1/Stage2).
Gera relatórios automáticos de drift, correlação, outliers e balanceamento temporal.
"""
import argparse, json
from dataclasses import dataclass
from typing import List, Optional
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors
from pathlib import Path

def _is_number_series(s): return pd.api.types.is_numeric_dtype(s)
def _safe_num(df): return df.replace([np.inf, -np.inf], np.nan).dropna()
def _class_masks(y): return {"pos": y > 0, "neg": y < 0, "zero": y == 0}

def ks_table(train_df, future_df, features):
    rows = []
    train, future = _safe_num(train_df[features]), _safe_num(future_df[features])
    for f in features:
        ks_p = ks_2samp(train[f], future[f]).pvalue if len(train[f]) and len(future[f]) else np.nan
        rows.append({
            "feature": f,
            "ks_pvalue": float(ks_p),
            "mean_diff": float(abs(train[f].mean() - future[f].mean())),
            "std_diff": float(abs(train[f].std(ddof=0) - future[f].std(ddof=0))),
            "train_mean": float(train[f].mean()), "future_mean": float(future[f].mean()),
            "train_std": float(train[f].std(ddof=0)), "future_std": float(future[f].std(ddof=0))
        })
    return pd.DataFrame(rows).sort_values("ks_pvalue")

def outlier_rules_by_class(df, features, y):
    rules, masks = {}, _class_masks(y)
    for f in features:
        rules[f] = {}
        for cname, m in masks.items():
            x = df.loc[m, f].dropna()
            if len(x) < 10: continue
            q1, q3 = x.quantile([0.25, 0.75]); iqr = q3 - q1
            rules[f][cname] = (float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr))
    return rules

def high_corr_pairs(df, features, threshold=0.9):
    corr, rows = df[features].corr().abs(), []
    for i, fi in enumerate(features):
        for j, fj in enumerate(features):
            if j <= i: continue
            c = float(corr.loc[fi, fj])
            if c >= threshold: rows.append({"f1": fi, "f2": fj, "abs_corr": c})
    return pd.DataFrame(rows).sort_values("abs_corr", ascending=False)

def knn_density(df, features, y, n_neighbors=11):
    masks, rows = _class_masks(y), []
    for cname, m in masks.items():
        X = _safe_num(df.loc[m, features])
        if len(X) < n_neighbors + 1: continue
        nn = NearestNeighbors(n_neighbors=n_neighbors).fit(X.values)
        dists, _ = nn.kneighbors(X.values)
        rows.append({"class": cname, "n": len(X), "knn_mean_dist": float(np.mean(dists[:,1:]))})
    return pd.DataFrame(rows)

def recommend_keep_per_bin(pos_neg_ratio):
    if pos_neg_ratio < 1.6: return {"neg":30,"zero":6,"pos":60}
    elif pos_neg_ratio > 2.6: return {"neg":30,"zero":6,"pos":115}
    else: return {"neg":30,"zero":6,"pos":90}

@dataclass
class Config:
    train_csv: str; future_csv: str; label_col: str; time_col: str; symbol_col: str
    features: Optional[List[str]]; corr_threshold: float; knn_neighbors: int
    ks_top_n: int; outdir: str

def main(cfg: Config):
    outdir = Path(cfg.outdir); outdir.mkdir(parents=True, exist_ok=True)
    train, future = pd.read_csv(cfg.train_csv), pd.read_csv(cfg.future_csv)

    drops = {cfg.label_col, cfg.time_col, cfg.symbol_col}
    features = cfg.features or [c for c in train.columns if c not in drops and _is_number_series(train[c])]

    drift_df = ks_table(train, future, features); drift_df.to_csv(outdir/"drift_ks.csv", index=False)
    rules = outlier_rules_by_class(train, features, train[cfg.label_col])
    json.dump(rules, open(outdir/"outliers_rules.json","w"), indent=2)
    high_corr_pairs(train, features, cfg.corr_threshold).to_csv(outdir/"high_corr_pairs.csv", index=False)
    knn_density(train, features, train[cfg.label_col], cfg.knn_neighbors).to_csv(outdir/"knn_density.csv", index=False)

    y_abs = train[cfg.label_col].abs().replace([np.inf, -np.inf], np.nan).dropna()
    eps = float(np.quantile(y_abs, 0.2)) if len(y_abs) else 0.0
    fragile_frac = float((train[cfg.label_col].abs() <= eps).mean())
    n_pos, n_neg = (train[cfg.label_col]>0).sum(), (train[cfg.label_col]<0).sum()
    pos_neg_ratio = float(n_pos / max(n_neg, 1)); keep_rec = recommend_keep_per_bin(pos_neg_ratio)

    summary = {
        "n_train": len(train),"n_future": len(future),
        "n_features": len(features),"features_used": features,
        "pos_neg_ratio_train": pos_neg_ratio,"keep_per_bin_recommendation": keep_rec,
        "fragile_label_eps": eps,"fragile_label_fraction": fragile_frac,
    }
    json.dump(summary, open(outdir/"summary.json","w"), indent=2, ensure_ascii=False)
    drift_df.sort_values("ks_pvalue").head(cfg.ks_top_n).to_csv(outdir/"drift_ks_topn.csv", index=False)
    print(f"[OK] Relatório gerado em {outdir.resolve()} | pos/neg={pos_neg_ratio:.2f} keep={keep_rec}")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--train",required=True); p.add_argument("--future",required=True)
    p.add_argument("--label",required=True); p.add_argument("--time",required=True); p.add_argument("--symbol",required=True)
    p.add_argument("--features",default=""); p.add_argument("--corr-threshold",type=float,default=0.9)
    p.add_argument("--knn-neighbors",type=int,default=11); p.add_argument("--ks-top-n",type=int,default=20)
    p.add_argument("--outdir",default="scout_out")
    a=p.parse_args()
    features=[s.strip() for s in a.features.split(",") if s.strip()] if a.features else None
    main(Config(a.train,a.future,a.label,a.time,a.symbol,features,a.corr_threshold,a.knn_neighbors,a.ks_top_n,a.outdir))
