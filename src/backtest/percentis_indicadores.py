from typing import List, Dict, Any, Optional, Union
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from load_data import load_data

def auto_select_indicadores_simples(
    trades: Union[List[Dict[str, Any]], pd.DataFrame],
    vencedorPor: str = "lucro",           # "lucro" ou "variacao"
    topK: int = 1,
    blacklist: Optional[set] = None,   # <<< aqui a blacklist
    whitelist: Optional[set] = None,
    direcao_cfg: Optional[Dict[str, str]] = None,   # por indicador: "min"|"max"|"both" # direcao_cfg={"vwap3c": "max"})
    default_direcao: str = "min",               # GLOBAL: "auto"|"min"|"max"|"both" # min → é a regra global.
    minSamplesFeature: float = 0.6,       # % mínima de valores não-NaN por feature
    only_minmax: bool = True,             # retorna só min/max (sem range)
    allowed_cols: Optional[set] = None,   # se quiser restringir manualmente
) -> List[Dict[str, Any]]:
    """
    Retorna uma lista de indicadores ordenados por importância, com direção min/max.
    Formato de cada item:
      { "nome": "rsi3c", "min": True, "max": False, "score": 0.74 }
    """

    # ---- flatten básico: DataFrame com colunas de entrada.* no topo ----
    if isinstance(trades, pd.DataFrame):
        df = trades.copy()
    else:
        rows = []
        for t in trades:
            ent = (t.get("entrada") or {})
            rows.append(ent)   # só entrada!
        df = pd.DataFrame(rows)

    if df.empty:
        return []

    # ---- target (y) ----
    if vencedorPor == "lucro":
        # y = (pd.to_numeric(df.get("lucro"), errors="coerce") > 0).astype(int)
        y = pd.Series([(1 if (tt.get("lucro",0) > 0) else 0) for tt in trades])
    else:  # "variacao"
        # y = (pd.to_numeric(df.get("porcentagemVariacao"), errors="coerce") > 0).astype(int)
        y = pd.Series([(1 if (tt.get("porcentagemVariacao",0) > 0) else 0) for tt in trades])

    # --- aplica whitelist se definida ---
    if whitelist is not None:
        df = df[[c for c in df.columns if c in whitelist]]

    # --- remove colunas indesejadas (blacklist) ---
    if blacklist is not None:
        df = df.drop(columns=[c for c in df.columns if c in blacklist], errors="ignore")

    # ---- universo de colunas permitidas: apenas as que vêm de entrada ----
    # heurística: considere tudo que NÃO seja metadata/resultado
    ban = {
        "lucro","porcentagemVariacao","tipo","precoCompra","precoVenda",
        "valorInvestido","data","saldoApos","symbol","saida","entrada"
    }
    # se quiser, pode usar allowed_cols explícito
    if allowed_cols is None:
        cand = [c for c in df.columns if c not in ban]
    else:
        cand = [c for c in df.columns if c in allowed_cols and c not in ban]

    X = df[cand].select_dtypes(include=["number"]).copy()
    if X.empty:
        return []

    # ---- filtro de cobertura & variância ----
    keep = []
    for c in X.columns:
        notna = X[c].notna().mean()
        if notna >= minSamplesFeature and X[c].nunique(dropna=True) > 5:
            keep.append(c)
    X = X[keep]
    if X.empty:
        return []

    # ---- imputação simples + z-score + clip (estabilidade) ----
    med = X.median(numeric_only=True)
    X = X.fillna(med)
    mu = X.mean()
    sd = X.std().replace(0, 1.0)
    Z = (X - mu) / sd
    Z = Z.clip(-8.0, 8.0)

    # ---- importância: AUC univariado (simples e robusto) ----
    def auc_uni(col: pd.Series, yy: pd.Series) -> float:
        vals = col.values
        # se só uma classe no y, AUC não informa → 0.5
        if len(np.unique(yy.values)) < 2:
            return 0.5
        try:
            a = roc_auc_score(yy.values, vals)
            a = max(a, 1.0 - a)  # simetriza (0.5..1.0)
            if not np.isfinite(a):
                a = 0.5
            return float(a)
        except Exception:
            return 0.5

    auc_scores = {c: auc_uni(Z[c], y) for c in Z.columns}
    ordem = sorted(auc_scores.items(), key=lambda kv: kv[1], reverse=True)[:max(1, topK)]
    selecionados = [c for c, _ in ordem]

    # ---- direção: top vs bottom (quintis). Se topo ganha → min; senão → max ----
    saida: List[Dict[str, Any]] = []
    for col in selecionados:
        s = Z[col]

        # --- direção automática (quintis topo vs fundo) ---
        try:
            qs = np.quantile(s.values, [0.2, 0.4, 0.6, 0.8])
        except Exception:
            qs = np.array([-0.842, -0.253, 0.253, 0.842])
        bins = np.digitize(s.values, qs, right=True)  # 0..4
        win_by_bin = pd.Series(y.values).groupby(bins).mean()
        top = float(win_by_bin.get(4, np.nan))
        bot = float(win_by_bin.get(0, np.nan))
        if np.isfinite(top) and np.isfinite(bot):
            use_min_auto = (top >= bot)
        else:
            with np.errstate(all='ignore'):
                corr = np.corrcoef(s.values, y.values)[0, 1]
            if not np.isfinite(corr):
                corr = 0.0
            use_min_auto = (corr >= 0)

        # --- aplica overrides ---
        # 1) por-indicador (se houver)
        choice = None
        if direcao_cfg and col in direcao_cfg:
            v = direcao_cfg[col].lower()
            if v in ("min","max","both"):
                choice = v

        # 2) global (se não houve override por-indicador)
        if choice is None:
            v = (default_direcao or "auto").lower()
            if v in ("min","max","both"):
                choice = v
            else:
                choice = "auto"

        # 3) resultado final para este indicador
        if choice == "min":
            use_min = True;  use_both = False
        elif choice == "max":
            use_min = False; use_both = False
        elif choice == "both":
            use_min = True;  use_both = True
        else:  # "auto"
            use_min = use_min_auto; use_both = False

        saida.append({
            "nome": col,
            "min": True if (use_min or use_both) else False,
            "max": True if ((not use_min) or use_both) else False,
            "score": float(auc_scores[col]),
        })

    return saida


if __name__ == "__main__":
    dados_json_treino, dados_json_teste = load_data(1719878400000, 1722556800000, 1719878400000, 1722556800000, "trades0.json")
    # trades_similares = [...]  # seu dataset A já filtrado por KNN/radius/timeframe
    core = auto_select_indicadores_simples(dados_json_teste, vencedorPor="lucro", topK=5)
    print(core)