# run_id.py — ID único e legível para configurações de walk-forward
import hashlib, json
import pandas as pd

# Helper: normaliza DateOffset em dict estável
def _encode_offset(off: pd.DateOffset):
    """
    Transforma DateOffset em um dict estável. Funciona para DateOffset(months=6),
    weeks=..., days=..., hours=..., etc.
    """
    if off is None:
        return None
    d = {}
    # Muitos DateOffset guardam argumentos em .kwds
    if hasattr(off, "kwds") and isinstance(off.kwds, dict):
        for k, v in off.kwds.items():
            d[k] = int(v)
    # 'n' (ex.: BusinessMonthBegin(n=1)) e afins
    if hasattr(off, "n") and off.n is not None:
        d["_n"] = int(off.n)
    # Nome/classe do offset, para distinguir tipos (ex.: BMonthEnd vs MonthEnd)
    d["_cls"] = off.__class__.__name__
    return dict(sorted(d.items(), key=lambda kv: kv[0]))

def _encode_ts(ts: pd.Timestamp | None):
    if ts is None:
        return None
    # ISO sem timezone para estabilidade (ou use .isoformat() se quiser manter tz)
    return ts.tz_localize(None).isoformat()

def config_to_fingerprint_dict(cfg, extras: dict | None = None):
    """
    Constrói um dicionário ordenável a partir de WFConfig (ou estrutura equivalente),
    pronto para virar JSON determinístico.
    """
    base = {
        "data_start": _encode_ts(cfg.data_start),
        "data_end":   _encode_ts(cfg.data_end),
        "train_window": _encode_offset(cfg.train_window),
        "test_window":  _encode_offset(cfg.test_window),
        "step":         _encode_offset(cfg.step),
        "expanding": bool(cfg.expanding),
        "embargo":   _encode_offset(cfg.embargo),
    }
    if extras:
        # Extras úteis: dataset, modelo, seed, universo de pares, fees, etc.
        # Ex.: {"dataset":"binance_4h", "model":"xgb_v11", "seed":42, "universe":"top62"}
        base["extras"] = extras
    return base

def _short_hash(s: str, n: int = 12) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:n]

def make_run_id(cfg, extras: dict | None = None, hash_len: int = 12) -> tuple[str, str]:
    """
    Retorna (run_name_legivel, run_hash_curto).
    - run_name_legivel: bom para pasta/arquivo (sem espaços)
    - run_hash_curto:   chave curta e estável para lookup/cache
    """
    fp = config_to_fingerprint_dict(cfg, extras=extras)
    j = json.dumps(fp, sort_keys=True, separators=(",", ":"))
    h = _short_hash(j, n=hash_len)

    # Nome legível (slug): datas + janelas; extras (se houver) entram resumidos
    tw = fp["train_window"]; tv = fp["test_window"]; st = fp["step"]; em = fp["embargo"]
    def _fmt_off(d): 
        if not d: return "0"
        # mostra meses/semanas/dias/horas se existirem
        parts = []
        for k in ("years","months","weeks","days","hours","minutes","seconds"):
            if k in d and d[k]:
                parts.append(f"{d[k]}{k[0]}")
        if "_cls" in d and d["_cls"] not in ("DateOffset",):
            parts.append(d["_cls"])
        return "-".join(parts) if parts else "0"

    name = (
        f"WF_{fp['data_start'][:10]}_{fp['data_end'][:10]}"
        f"_TRN{_fmt_off(tw)}_TST{_fmt_off(tv)}_STEP{_fmt_off(st)}"
        f"_EXP{int(fp['expanding'])}_EMB{_fmt_off(em)}"
    )
    if extras:
        # anexa alguns campos curtos dos extras (se existirem)
        tag_bits = []
        for k in ("dataset","model","seed","universe","fees"):
            if k in extras:
                tag_bits.append(f"{k[:3]}={extras[k]}")
        if tag_bits:
            name += "_" + "_".join(str(x).replace(" ", "") for x in tag_bits)

    # Acrescenta hash curto ao final para unicidade garantida
    name = f"{name}_{h}"
    return name, h

