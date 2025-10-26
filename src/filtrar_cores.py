from __future__ import annotations
from typing import Dict, Optional, Tuple
import pandas as pd
import numpy as np

def rank_strategies_from_dict(
    data: Dict[str, Dict],
    *,
    # pesos das métricas para o consenso
    weights: Dict[str, float] = None,                 # ex: {"expectancy":0.4, "profit_factor":0.4, "rentabilidade":0.2}
    method: str = "rank",                             # "rank" (robusto) ou "zscore"
    # filtros
    min_trades: int = 15,                             # mínimo de operações exigido
    dynamic_min: bool = False,                        # se True, ajusta min_trades dinamicamente
    dynamic_q: float = 0.50,                          # quantil p/ dinâmico (0.5 = mediana)
    extra_filters: Dict[str, Tuple[str, float]] = None,  # ex: {"expectancy":(">",0), "profit_factor":(">",1)}
    # deduplicação a_b ≡ b_a
    dedup: bool = True,
    # penalização por poucos trades (multiplicador do score final)
    trade_penalty: str = "linear",                    # "none" | "linear" | "sqrt" | "logistic"
    trade_ref: int = 20,                              # referência para weight de trades (ex.: 20 operações)
    trade_cap: float = 1.0,                           # teto do multiplicador (normalmente 1.0)
    # saída
    top_k: Optional[int] = 20,                        # Top-X; None = tudo
) -> pd.DataFrame:
    """
    Ranqueia estratégias por score de consenso a partir de um dicionário {id: métricas}.
    Retorna um DataFrame ordenado (Top-X se top_k>0), com colunas:
      ['strategy_id','total_operacoes','score_consensus','rank_<métricas>', <métricas>...,'trade_weight']
    """
    # ---------- defaults ----------
    if weights is None:
        weights = {"expectancy": 0.4, "profit_factor": 0.4, "rentabilidade": 0.2}
    if extra_filters is None:
        extra_filters = {"expectancy": (">", 0.0), "profit_factor": (">", 1.0)}
    metrics_needed = list(weights.keys())

    # ---------- monta DataFrame ----------
    if not data:
        raise ValueError("data vazio.")
    df = pd.DataFrame.from_dict(data, orient="index").reset_index(drop=True)
    if "strategy_id" not in df.columns:
        # garante a coluna de id
        if "id" in df.columns:
            df["strategy_id"] = df["id"].astype(str)
        else:
            # tenta derivar da key original
            df["strategy_id"] = [d.get("id") for d in data.values()]
            if df["strategy_id"].isna().any():
                df["strategy_id"] = list(data.keys())

    # checagem básica de colunas
    needed = ["strategy_id", "total_operacoes"] + metrics_needed
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes: {missing}")

    dff = df.copy()

    # ---------- min_trades dinâmico (opcional) ----------
    if dynamic_min:
        q = float(dff["total_operacoes"].quantile(dynamic_q))
        min_trades = max(int(min_trades), int(np.floor(q)))

    # ---------- filtros mínimos ----------
    dff = dff[dff["total_operacoes"] >= int(min_trades)]
    for col, (op, val) in extra_filters.items():
        if col not in dff.columns:
            continue
        if op == ">":   dff = dff[dff[col] >  val]
        elif op == ">=": dff = dff[dff[col] >= val]
        elif op == "<":  dff = dff[dff[col] <  val]
        elif op == "<=": dff = dff[dff[col] <= val]
        elif op == "==": dff = dff[dff[col] == val]
        else:
            raise ValueError(f"Operador não suportado: {op}")

    if dff.empty:
        # raise ValueError("Nenhuma estratégia após filtros. Ajuste min_trades/extra_filters.")
        print("⚠️ Nenhuma estratégia após filtros. Ajuste min_trades/extra_filters.")
        return pd.DataFrame()  # Retorna DataFrame vazio em vez de erro
    # ---------- normalização das métricas ----------
    def norm_series(s: pd.Series, m: str) -> pd.Series:
        mm = method.lower()
        if mm == "rank":
            return s.rank(pct=True)  # 0..1
        elif mm == "zscore":
            mu, sd = s.mean(), s.std(ddof=0)
            if sd == 0 or np.isnan(sd):
                return pd.Series(0.5, index=s.index)  # neutro
            z = (s - mu) / sd
            # mapeia z para ~0..1 via normal CDF aprox
            from math import erf, sqrt
            return 0.5 * (1.0 + (z/np.sqrt(2)).apply(lambda x: erf(x)))
        else:
            raise ValueError("method deve ser 'rank' ou 'zscore'.")

    for m in metrics_needed:
        dff[f"rank_{m}"] = norm_series(dff[m], m)

    # ---------- score de consenso (pesos) ----------
    total_w = float(sum(abs(w) for w in weights.values()))
    if total_w <= 0:
        raise ValueError("Soma de pesos deve ser > 0.")
    score = 0.0
    for m, w in weights.items():
        score = score + (float(w) * dff[f"rank_{m}"])
    dff["score_consensus"] = score / total_w

    # ---------- penalização por poucos trades ----------
    n = dff["total_operacoes"].astype(float).clip(lower=0.0)

    if trade_penalty.lower() == "none":
        trade_weight = np.ones_like(n)
    elif trade_penalty.lower() == "linear":
        # cresce linearmente até trade_ref
        trade_weight = (n / float(trade_ref)).clip(0.0, trade_cap)
    elif trade_penalty.lower() == "sqrt":
        # suaviza (menos punição p/ poucos, menos benefício p/ muitos)
        trade_weight = np.sqrt(n / float(trade_ref)).clip(0.0, trade_cap)
    elif trade_penalty.lower() == "logistic":
        # curva sigmoide: ~0 com poucos, ~1 com suficientes
        # midpoint em trade_ref, inclinação 0.3 (ajuste se quiser)
        k = 0.3
        trade_weight = 1.0 / (1.0 + np.exp(-k * (n - float(trade_ref))))
        trade_weight = trade_weight * trade_cap
    else:
        raise ValueError("trade_penalty deve ser 'none'|'linear'|'sqrt'|'logistic'.")

    dff["trade_weight"] = trade_weight
    dff["score_consensus"] = dff["score_consensus"] * dff["trade_weight"]

    # ---------- dedup a_b ≡ b_a ----------
    if dedup:
        def norm_id(s: str) -> str:
            parts = str(s).split("_")
            return "__".join(sorted(parts))
        dff["sid_group"] = dff["strategy_id"].map(norm_id)
        dff = (
            dff.sort_values(["score_consensus","expectancy","profit_factor","rentabilidade"], ascending=False)
               .groupby("sid_group", as_index=False)
               .first()
        )

    # ---------- ordena e corta ----------
    dff = dff.sort_values(["score_consensus","expectancy","profit_factor","rentabilidade"], ascending=False)
    if top_k is not None and top_k > 0:
        dff = dff.head(int(top_k))

    # ---------- organiza colunas úteis ----------
    cols = ["strategy_id","total_operacoes","score_consensus","trade_weight"]
    for m in metrics_needed:
        cols.append(f"rank_{m}")
        cols.append(m)
    for extra in ["win_rate","saldo_final","rentabilidade","expectancy","profit_factor","lucro_total","operacoes_com_lucro","operacoes_com_prejuizo","perda_total"]:
        if extra not in cols and extra in dff.columns:
            cols.append(extra)

    return dff[[c for c in cols if c in dff.columns]]

if __name__ == "__main__":
    data2 = {
    'pb7c_estocasticoD5c': {'id': 'pb7c_estocasticoD5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_obv3c': {'id': 'pb7c_obv3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_atr': {'id': 'pb7c_atr', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_force30m9Btc': {'id': 'pb7c_force30m9Btc', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1},
    'pb7c_emAlta30m': {'id': 'pb7c_emAlta30m', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_mfi7c': {'id': 'pb7c_mfi7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_adx30mBtc': {'id': 'pb7c_adx30mBtc', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1},
    'pb7c_estocasticoD': {'id': 'pb7c_estocasticoD', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_histograma7c': {'id': 'pb7c_histograma7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_lat20': {'id': 'pb7c_lat20', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_estocasticoK7c': {'id': 'pb7c_estocasticoK7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_signal7c': {'id': 'pb7c_signal7c', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1},
    'pb7c_lat20BTC': {'id': 'pb7c_lat20BTC', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_vwap7c': {'id': 'pb7c_vwap7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_mm20': {'id': 'pb7c_mm20', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1},
    'pb7c_bandwidth': {'id': 'pb7c_bandwidth', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_macd3c': {'id': 'pb7c_macd3c', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1},
    'pb7c_histograma': {'id': 'pb7c_histograma', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1},
    'pb7c_bandwidth3c': {'id': 'pb7c_bandwidth3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_lat10': {'id': 'pb7c_lat10', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_volume3c': {'id': 'pb7c_volume3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0},
    'pb7c_signal3c': {'id': 'pb7c_signal3c', 'saldo_final': 997.27, 'rentabilidade': -0.27, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.73, 'expectancy': -2.73, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1},
    'pb7c_rsi': {'id': 'pb7c_rsi', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_histograma3c': {'id': 'pb7c_histograma3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_adx3c': {'id': 'pb7c_adx3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_mfi': {'id': 'pb7c_mfi', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_emAlta15mBtc': {'id': 'pb7c_emAlta15mBtc', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_force15mBtc': {'id': 'pb7c_force15mBtc', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_estocasticoD3c': {'id': 'pb7c_estocasticoD3c', 'saldo_final': 995.14, 'rentabilidade': -0.49, 'win_rate': 0.0, 'total_operacoes': 2, 'lucro_total': 0, 'perda_total': 4.86, 'expectancy': -2.43, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 2}, 'pb7c_force15m20': {'id': 'pb7c_force15m20', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_macd': {'id': 'pb7c_macd', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_estocasticoK5c': {'id': 'pb7c_estocasticoK5c', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_rsi5c': {'id': 'pb7c_rsi5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_volume7c': {'id': 'pb7c_volume7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_force5m9Btc': {'id': 'pb7c_force5m9Btc', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_emAlta30mBtc': {'id': 'pb7c_emAlta30mBtc', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_adx': {'id': 'pb7c_adx', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_lat15': {'id': 'pb7c_lat15', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_macd7c': {'id': 'pb7c_macd7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_rsi7c': {'id': 'pb7c_rsi7c', 'saldo_final': 997.27, 'rentabilidade': -0.27, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.73, 'expectancy': -2.73, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_mfi3c': {'id': 'pb7c_mfi3c', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_force5m9': {'id': 'pb7c_force5m9', 'saldo_final': 997.27, 'rentabilidade': -0.27, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.73, 'expectancy': -2.73, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_signal5c': {'id': 'pb7c_signal5c', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_roc3c': {'id': 'pb7c_roc3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_signal': {'id': 'pb7c_signal', 'saldo_final': 997.27, 'rentabilidade': -0.27, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.73, 'expectancy': -2.73, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_emAlta15m': {'id': 'pb7c_emAlta15m', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_obv5c': {'id': 'pb7c_obv5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_force5m20': {'id': 'pb7c_force5m20', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_bandwidth5c': {'id': 'pb7c_bandwidth5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_force30mBtc': {'id': 'pb7c_force30mBtc', 'saldo_final': 990.52, 'rentabilidade': -0.95, 'win_rate': 0.0, 'total_operacoes': 2, 'lucro_total': 0, 'perda_total': 9.48, 'expectancy': -4.74, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 2}, 'pb7c_pb': {'id': 'pb7c_pb', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_estocasticoK3c': {'id': 'pb7c_estocasticoK3c', 'saldo_final': 995.14, 'rentabilidade': -0.49, 'win_rate': 0.0, 'total_operacoes': 2, 'lucro_total': 0, 'perda_total': 4.86, 'expectancy': -2.43, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 2}, 'pb7c_roc7c': {'id': 'pb7c_roc7c', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_emAlta5m': {'id': 'pb7c_emAlta5m', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_emAlta5mBtc': {'id': 'pb7c_emAlta5mBtc', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_vwap3c': {'id': 'pb7c_vwap3c', 'saldo_final': 997.27, 'rentabilidade': -0.27, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.73, 'expectancy': -2.73, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_force15m9Btc': {'id': 'pb7c_force15m9Btc', 'saldo_final': 997.87, 'rentabilidade': -0.21, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.13, 'expectancy': -2.13, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_atr3c': {'id': 'pb7c_atr3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_histograma5c': {'id': 'pb7c_histograma5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_adx15mBtc': {'id': 'pb7c_adx15mBtc', 'saldo_final': 995.14, 'rentabilidade': -0.49, 'win_rate': 0.0, 'total_operacoes': 2, 'lucro_total': 0, 'perda_total': 4.86, 'expectancy': -2.43, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 2}, 'pb7c_vwap': {'id': 'pb7c_vwap', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_estocasticoD7c': {'id': 'pb7c_estocasticoD7c', 'saldo_final': 995.14, 'rentabilidade': -0.49, 'win_rate': 0.0, 'total_operacoes': 2, 'lucro_total': 0, 'perda_total': 4.86, 'expectancy': -2.43, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 2}, 'pb7c_pb5c': {'id': 'pb7c_pb5c', 'saldo_final': 997.27, 'rentabilidade': -0.27, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.73, 'expectancy': -2.73, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_mm50': {'id': 'pb7c_mm50', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_roc5c': {'id': 'pb7c_roc5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_mfi5c': {'id': 'pb7c_mfi5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_obv': {'id': 'pb7c_obv', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_force5mBtc': {'id': 'pb7c_force5mBtc', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_bandwidth7c': {'id': 'pb7c_bandwidth7c', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_force15m9': {'id': 'pb7c_force15m9', 'saldo_final': 995.14, 'rentabilidade': -0.49, 'win_rate': 0.0, 'total_operacoes': 2, 'lucro_total': 0, 'perda_total': 4.86, 'expectancy': -2.43, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 2}, 'pb7c_adx7c': {'id': 'pb7c_adx7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_force30m20': {'id': 'pb7c_force30m20', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_estocasticoK': {'id': 'pb7c_estocasticoK', 'saldo_final': 997.27, 'rentabilidade': -0.27, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 2.73, 'expectancy': -2.73, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_lat10BTC': {'id': 'pb7c_lat10BTC', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_lat15BTC': {'id': 'pb7c_lat15BTC', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_roc': {'id': 'pb7c_roc', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_pb3c': {'id': 'pb7c_pb3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_adx5c': {'id': 'pb7c_adx5c', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_volume': {'id': 'pb7c_volume', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_force30m9': {'id': 'pb7c_force30m9', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_volume5c': {'id': 'pb7c_volume5c', 'saldo_final': 995.14, 'rentabilidade': -0.49, 'win_rate': 0.0, 'total_operacoes': 2, 'lucro_total': 0, 'perda_total': 4.86, 'expectancy': -2.43, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 2}, 'pb7c_macd5c': {'id': 'pb7c_macd5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_rsi3c': {'id': 'pb7c_rsi3c', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'pb7c_vwap5c': {'id': 'pb7c_vwap5c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_obv7c': {'id': 'pb7c_obv7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'pb7c_atr5c': {'id': 'pb7c_atr5c', 'saldo_final': 992.64, 'rentabilidade': -0.74, 'win_rate': 0.0, 'total_operacoes': 1, 'lucro_total': 0, 'perda_total': 7.36, 'expectancy': -7.36, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 1}, 'estocasticoD5c_pb7c': {'id': 'estocasticoD5c_pb7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_obv3c': {'id': 'estocasticoD5c_obv3c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_atr': {'id': 'estocasticoD5c_atr', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_force30m9Btc': {'id': 'estocasticoD5c_force30m9Btc', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_emAlta30m': {'id': 'estocasticoD5c_emAlta30m', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_mfi7c': {'id': 'estocasticoD5c_mfi7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_adx30mBtc': {'id': 'estocasticoD5c_adx30mBtc', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_estocasticoD': {'id': 'estocasticoD5c_estocasticoD', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}, 'estocasticoD5c_histograma7c': {'id': 'estocasticoD5c_histograma7c', 'saldo_final': 1000.0, 'rentabilidade': 0.0, 'win_rate': 0.0, 'total_operacoes': 0, 'lucro_total': 0, 'perda_total': 0, 'expectancy': 0.0, 'profit_factor': 0.0, 'operacoes_com_lucro': 0, 'operacoes_com_prejuizo': 0}    # ... demais estratégias ...
    }

    # ======= DADOS SIMULADOS =======
    data = {
        "histograma_emAlta15m": {"id":"histograma_emAlta15m","saldo_final":1120,"rentabilidade":12.0,"win_rate":58.0,"total_operacoes":26,"lucro_total":27.8,"perda_total":15.6,"expectancy":1.85,"profit_factor":1.78,"operacoes_com_lucro":15,"operacoes_com_prejuizo":11},
        "emAlta15m_histograma": {"id":"emAlta15m_histograma","saldo_final":1120,"rentabilidade":12.0,"win_rate":58.0,"total_operacoes":26,"lucro_total":27.8,"perda_total":15.6,"expectancy":1.85,"profit_factor":1.78,"operacoes_com_lucro":15,"operacoes_com_prejuizo":11},

        "signal7c_histograma":  {"id":"signal7c_histograma","saldo_final":1185,"rentabilidade":18.5,"win_rate":55.0,"total_operacoes":20,"lucro_total":33.0,"perda_total":14.5,"expectancy":2.10,"profit_factor":2.27,"operacoes_com_lucro":11,"operacoes_com_prejuizo":9},
        "histograma_signal7c":  {"id":"histograma_signal7c","saldo_final":1185,"rentabilidade":18.5,"win_rate":55.0,"total_operacoes":20,"lucro_total":33.0,"perda_total":14.5,"expectancy":2.10,"profit_factor":2.27,"operacoes_com_lucro":11,"operacoes_com_prejuizo":9},

        "force15mBtc_emAlta15m": {"id":"force15mBtc_emAlta15m","saldo_final":1250,"rentabilidade":25.0,"win_rate":52.0,"total_operacoes":31,"lucro_total":45.2,"perda_total":20.1,"expectancy":2.05,"profit_factor":2.25,"operacoes_com_lucro":16,"operacoes_com_prejuizo":15},

        "force30m9Btc_volume3c": {"id":"force30m9Btc_volume3c","saldo_final":1100,"rentabilidade":10.0,"win_rate":50.0,"total_operacoes":18,"lucro_total":22.0,"perda_total":9.2,"expectancy":1.80,"profit_factor":2.39,"operacoes_com_lucro":9,"operacoes_com_prejuizo":9},

        "atr_histograma": {"id":"atr_histograma","saldo_final":1149,"rentabilidade":14.9,"win_rate":53.0,"total_operacoes":21,"lucro_total":28.1,"perda_total":11.9,"expectancy":1.72,"profit_factor":2.36,"operacoes_com_lucro":11,"operacoes_com_prejuizo":10},

        "pb7c_estocasticoK": {"id":"pb7c_estocasticoK","saldo_final":1075,"rentabilidade":7.5,"win_rate":49.0,"total_operacoes":17,"lucro_total":19.7,"perda_total":10.1,"expectancy":1.30,"profit_factor":1.95,"operacoes_com_lucro":8,"operacoes_com_prejuizo":9},
        "estocasticoK_pb7c": {"id":"estocasticoK_pb7c","saldo_final":1075,"rentabilidade":7.5,"win_rate":49.0,"total_operacoes":17,"lucro_total":19.7,"perda_total":10.1,"expectancy":1.30,"profit_factor":1.95,"operacoes_com_lucro":8,"operacoes_com_prejuizo":9},

        "adx3c_volume3c": {"id":"adx3c_volume3c","saldo_final":1068,"rentabilidade":6.8,"win_rate":51.0,"total_operacoes":15,"lucro_total":17.3,"perda_total":8.2,"expectancy":1.22,"profit_factor":2.11,"operacoes_com_lucro":8,"operacoes_com_prejuizo":7},
        "volume3c_adx3c": {"id":"volume3c_adx3c","saldo_final":1068,"rentabilidade":6.8,"win_rate":51.0,"total_operacoes":15,"lucro_total":17.3,"perda_total":8.2,"expectancy":1.22,"profit_factor":2.11,"operacoes_com_lucro":8,"operacoes_com_prejuizo":7},

        "estocasticoK_adx30mBtc": {"id":"estocasticoK_adx30mBtc","saldo_final":1111,"rentabilidade":11.1,"win_rate":52.0,"total_operacoes":20,"lucro_total":24.9,"perda_total":10.2,"expectancy":1.50,"profit_factor":2.44,"operacoes_com_lucro":10,"operacoes_com_prejuizo":10},

        "rsi3c_roc5c": {"id":"rsi3c_roc5c","saldo_final":1030,"rentabilidade":3.0,"win_rate":48.0,"total_operacoes":22,"lucro_total":15.5,"perda_total":12.5,"expectancy":0.36,"profit_factor":1.24,"operacoes_com_lucro":10,"operacoes_com_prejuizo":12},

        "macd_pb": {"id":"macd_pb","saldo_final":1020,"rentabilidade":2.0,"win_rate":47.0,"total_operacoes":16,"lucro_total":11.2,"perda_total":9.9,"expectancy":0.20,"profit_factor":1.13,"operacoes_com_lucro":7,"operacoes_com_prejuizo":9},

        "atr5c_obv7c": {"id":"atr5c_obv7c","saldo_final":994.0,"rentabilidade":-0.6,"win_rate":25.0,"total_operacoes":4,"lucro_total":5.8,"perda_total":11.8,"expectancy":-1.5,"profit_factor":0.49,"operacoes_com_lucro":1,"operacoes_com_prejuizo":3},

        "roc9c_emAlta15m": {"id":"roc9c_emAlta15m","saldo_final":1088,"rentabilidade":8.8,"win_rate":51.0,"total_operacoes":19,"lucro_total":20.4,"perda_total":10.4,"expectancy":1.05,"profit_factor":1.96,"operacoes_com_lucro":10,"operacoes_com_prejuizo":9},

        "rsi7c_adx": {"id":"rsi7c_adx","saldo_final":1005,"rentabilidade":0.5,"win_rate":50.0,"total_operacoes":12,"lucro_total":10.0,"perda_total":9.5,"expectancy":0.08,"profit_factor":1.05,"operacoes_com_lucro":6,"operacoes_com_prejuizo":6},

        "ema9_ema21": {"id":"ema9_ema21","saldo_final":1095,"rentabilidade":9.5,"win_rate":54.0,"total_operacoes":28,"lucro_total":26.5,"perda_total":13.2,"expectancy":0.95,"profit_factor":2.01,"operacoes_com_lucro":15,"operacoes_com_prejuizo":13},

        "bbands_break": {"id":"bbands_break","saldo_final":1012,"rentabilidade":1.2,"win_rate":46.0,"total_operacoes":14,"lucro_total":9.0,"perda_total":8.2,"expectancy":0.15,"profit_factor":1.10,"operacoes_com_lucro":6,"operacoes_com_prejuizo":8},

        "trend_follow": {"id":"trend_follow","saldo_final":1208,"rentabilidade":20.8,"win_rate":57.0,"total_operacoes":38,"lucro_total":49.5,"perda_total":20.1,"expectancy":1.55,"profit_factor":2.46,"operacoes_com_lucro":22,"operacoes_com_prejuizo":16},

        "mean_revert": {"id":"mean_revert","saldo_final":1040,"rentabilidade":4.0,"win_rate":52.0,"total_operacoes":24,"lucro_total":15.0,"perda_total":11.0,"expectancy":0.45,"profit_factor":1.36,"operacoes_com_lucro":12,"operacoes_com_prejuizo":12},

        "momemtum_fast": {"id":"momemtum_fast","saldo_final":1118,"rentabilidade":11.8,"win_rate":49.0,"total_operacoes":18,"lucro_total":20.8,"perda_total":10.0,"expectancy":1.20,"profit_factor":2.08,"operacoes_com_lucro":9,"operacoes_com_prejuizo":9},

        "swing_mix": {"id":"swing_mix","saldo_final":1155,"rentabilidade":15.5,"win_rate":53.0,"total_operacoes":32,"lucro_total":34.7,"perda_total":16.5,"expectancy":1.35,"profit_factor":2.10,"operacoes_com_lucro":17,"operacoes_com_prejuizo":15},

        "breakout_rsi": {"id":"breakout_rsi","saldo_final":1055,"rentabilidade":5.5,"win_rate":48.0,"total_operacoes":21,"lucro_total":16.0,"perda_total":12.0,"expectancy":0.38,"profit_factor":1.33,"operacoes_com_lucro":10,"operacoes_com_prejuizo":11},

        "fail_case": {"id":"fail_case","saldo_final":930,"rentabilidade":-7.0,"win_rate":41.0,"total_operacoes":22,"lucro_total":9.0,"perda_total":16.0,"expectancy":-0.32,"profit_factor":0.56,"operacoes_com_lucro":9,"operacoes_com_prejuizo":13}
    }

    ranked = rank_strategies_from_dict(
        data,
        weights={"expectancy":0.4,"profit_factor":0.4,"rentabilidade":0.2},
        method="rank",
        min_trades=10,             # piso mínimo
        dynamic_min=True,          # elevar min_trades até o quantil (ex.: mediana)
        dynamic_q=0.50,
        dedup=True,
        trade_penalty="sqrt",      # "none" | "linear" | "sqrt" | "logistic"
        trade_ref=20,              # referência: atinge ~peso 1 em ~20 trades (depende do modo)
        trade_cap=1.0,
        top_k=20
    )

    print(ranked.head(10))