from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

# --- helpers mínimos ---

def _to_df_trades(x):
    """Aceita DataFrame ou list[dict] no formato dos trades; achata entrada.* em colunas."""
    if isinstance(x, pd.DataFrame):
        return x
    rows = []
    for t in x:  # list[dict]
        base = {k: v for k, v in t.items() if k != "entrada"}
        ent  = (t.get("entrada") or {})
        rows.append({**base, **ent})
    return pd.DataFrame(rows)

def _calc_metrics_local(df: pd.DataFrame, vencedorPor: str, usarRentabilidadeEm: str) -> Dict[str, float]:
    if df is None or df.empty:
        return dict(winrate=np.nan, rentabilidadeMedia=np.nan, expectancy=np.nan, profitFactor=np.nan)
    if vencedorPor == "lucro":
        wins = df["lucro"] > 0
        gains = df.loc[wins, "lucro"].astype(float)
        losses = df.loc[~wins, "lucro"].astype(float)
        rent_col = usarRentabilidadeEm if usarRentabilidadeEm in df.columns else "porcentagemVariacao"
    else:
        wins = df["porcentagemVariacao"] > 0
        gains = df.loc[wins, "porcentagemVariacao"].astype(float)
        losses = df.loc[~wins, "porcentagemVariacao"].astype(float)
        rent_col = "porcentagemVariacao"
    n = len(df)
    winrate = wins.mean() if n else np.nan
    rentab  = df[rent_col].astype(float).mean() if n else np.nan
    avg_gain = gains.mean() if len(gains) else 0.0
    avg_loss_abs = (-losses[losses < 0]).mean() if (len(losses) and (losses < 0).any()) else 0.0
    expectancy = (winrate * avg_gain) - ((1 - winrate) * avg_loss_abs) if n else np.nan
    sum_g = gains[gains > 0].sum() if len(gains) else 0.0
    sum_l = (-losses[losses < 0]).sum() if len(losses) else 0.0
    pf = (sum_g / sum_l) if sum_l > 0 else np.inf
    return dict(winrate=float(winrate), rentabilidadeMedia=float(rentab), expectancy=float(expectancy), profitFactor=float(pf))

def _cfg_map_from_list(indicadores_cfg):
    m = {}
    if indicadores_cfg:
        for it in indicadores_cfg:
            nome = it.get("nome") or it.get("indicator") or it.get("id")
            if nome:
                m[nome] = {"min": bool(it.get("min", False)), "max": bool(it.get("max", False))}
    return m

# --- função principal ---

def simular_aplicacao_cortes(
    df_eval,
    res: Dict[str, Any],
    indicadores: Optional[List[str]] = None,
    indicadores_cfg: Optional[List[Dict[str, Any]]] = None,
    combinacao: str = "AND",
    vencedorPor: Optional[str] = None,
    usarRentabilidadeEm: str = "porcentagemVariacao",
    report_baseline: bool = True,
    diagnostico: bool = False,   # <<--- NOVO
):
    df = _to_df_trades(df_eval).copy()
    total = len(df)

    cfg_map = _cfg_map_from_list(indicadores_cfg)  # <- NOVO

    params = res.get("parametros", {}) or {}
    vencedorPor = vencedorPor or params.get("vencedorPor", "lucro")

    mp = res.get("melhoresPorIndicador", {}) or {}
    if not mp:
        saida = {
            "nTrades": 0,
            "cobertura": 0.0 if total else np.nan,
            "metricas": _calc_metrics_local(df.iloc[0:0], vencedorPor, usarRentabilidadeEm),
            "indicadores_usados": [],
            "indicadores_faltantes": []
        }
        if report_baseline:
            saida["baseline"] = _calc_metrics_local(df, vencedorPor, usarRentabilidadeEm)
            saida["lift"] = {k: np.nan for k in ["winrate","rentabilidadeMedia","expectancy","profitFactor"]}
        if diagnostico:
            saida["diagnostico"] = {"total": total, "resumo": [], "resto_final": 0}
        return saida

    nomes = indicadores or list(mp.keys())

    # construir máscaras por indicador + diagnóstico
    masks, usados, faltantes = [], [], []
    diag_rows = []
    mask_and = pd.Series(True, index=df.index)

    for nome in nomes:
        fx = mp.get(nome)
        if not fx:
            faltantes.append(nome); continue

        col = fx.get("indicador", nome)
        if col not in df.columns:
            faltantes.append(nome); continue

        s = pd.to_numeric(df[col], errors="coerce")
        tipo = fx.get("tipoFaixa")

        # qual lado(s) aplicar conforme config
        cfg = cfg_map.get(nome, {"min": True, "max": True})  # default: ambos se não especificar
        use_min, use_max = cfg["min"], cfg["max"]

        # constrói máscara respeitando cfg
        if tipo == "range":
            lo = fx.get("limiteInferior"); hi = fx.get("limiteSuperior")
            if lo is None or hi is None:
                faltantes.append(nome); continue
            if use_min and use_max:
                m = (s >= float(lo)) & (s <= float(hi))
                desc = f"{col} in [{float(lo):.6g}, {float(hi):.6g}]"
            elif use_min and not use_max:
                m = s >= float(lo)
                desc = f"{col} >= {float(lo):.6g}  (respeitando cfg: só min)"
            elif use_max and not use_min:
                m = s <= float(hi)
                desc = f"{col} <= {float(hi):.6g}  (respeitando cfg: só max)"
            else:
                # cfg pediu não aplicar nada desse indicador
                continue

        elif tipo == "min":
            lim = fx.get("limiteInferior", fx.get("limiteSuperior", fx.get("limite")))
            if lim is None or not use_min:
                # não aplica se cfg não permite min
                continue
            m = s >= float(lim)
            desc = f"{col} >= {float(lim):.6g}"

        elif tipo == "max":
            lim = fx.get("limiteSuperior", fx.get("limiteInferior", fx.get("limite")))
            if lim is None or not use_max:
                # não aplica se cfg não permite max
                continue
            m = s <= float(lim)
            desc = f"{col} <= {float(lim):.6g}"

        else:
            faltantes.append(nome); continue

        m = m.fillna(False)
        passa_solo = int(m.sum())

        if combinacao.upper() == "AND":
            mask_and &= m
            resto_and = int(mask_and.sum())
        else:
            mask_and |= m
            resto_and = int(mask_and.sum())

        masks.append(m)
        usados.append(nome)

        if diagnostico:
            # stats da coluna ajudam a ver se limite faz sentido
            col_stats = {
                "min": float(np.nanmin(s.values)) if s.notna().any() else np.nan,
                "median": float(np.nanmedian(s.values)) if s.notna().any() else np.nan,
                "p95": float(np.nanpercentile(s.values, 95)) if s.notna().any() else np.nan,
                "nan_pct": float(100 * s.isna().mean())
            }
            diag_rows.append({
                "indicador": nome,
                "corte": desc,
                "passa_solo": passa_solo,
                ("resto_AND" if combinacao.upper()=="AND" else "resto_OR"): resto_and,
                "col_stats": col_stats
            })

    # aplicar máscara combinada
    if not masks:
        df_sub = df.iloc[0:0]
    else:
        df_sub = df[mask_and].copy()

    metricas_filtrado = _calc_metrics_local(df_sub, vencedorPor, usarRentabilidadeEm)

    saida = {
        "nTrades": int(len(df_sub)),
        "cobertura": (len(df_sub) / total) if total else np.nan,
        "metricas": metricas_filtrado,
        "indicadores_usados": usados,
        "indicadores_faltantes": sorted(set(faltantes))
    }

    if report_baseline:
        base = _calc_metrics_local(df, vencedorPor, usarRentabilidadeEm)
        def _safe_diff(a, b): return (a - b) if (np.isfinite(a) and np.isfinite(b)) else np.nan
        saida["baseline"] = base
        saida["lift"] = dict(
            winrate=_safe_diff(metricas_filtrado["winrate"], base["winrate"]),
            rentabilidadeMedia=_safe_diff(metricas_filtrado["rentabilidadeMedia"], base["rentabilidadeMedia"]),
            expectancy=_safe_diff(metricas_filtrado["expectancy"], base["expectancy"]),
            profitFactor=(metricas_filtrado["profitFactor"] - base["profitFactor"]
                          if (np.isfinite(metricas_filtrado["profitFactor"]) and np.isfinite(base["profitFactor"]))
                          else (np.inf if np.isfinite(metricas_filtrado["profitFactor"]) and not np.isfinite(base["profitFactor"]) else np.nan))
        )

    if diagnostico:
        saida["diagnostico"] = {
            "total": total,
            "resumo": diag_rows,
            "resto_final": int(df_sub.shape[0]),
            "combinacao": combinacao.upper()
        }

    return saida