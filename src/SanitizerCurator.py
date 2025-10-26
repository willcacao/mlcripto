from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Literal, Union
import math, re, hashlib, sys
import numpy as np

DataLike = Union[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]

# ---------------- Barra de Progresso ----------------

def print_dots(text='Carregando', count=0, max_dots=100, fill_char='.', extra=''):
    if max_dots <= 0: max_dots = 1
    count = min(max(count, 0), max_dots)
    dots = fill_char * count + ' ' * (max_dots - count)
    sys.stdout.write(f'\r\t{text} {int(100*count/max_dots):3d}% {dots} {extra}')
    sys.stdout.flush()
    if count == max_dots:
        sys.stdout.write('\n'); sys.stdout.flush()

# ---------------- Configurações ----------------

@dataclass
class Stage1Config:
    # CHAVE / BUCKET
    decimals: int = 1
    groupby_keys_top: List[str] = field(default_factory=lambda: ["symbol"])
    # usar todas as features ou apenas um subconjunto para formar a chave (hash)?
    feature_subset: Optional[List[str]] = None      # None => usa TODAS as features inferidas
    use_zscore_for_hash: bool = True                # normaliza (z-score) antes de arredondar para a chave

    # EXCLUSÕES DE CAMPOS (na formação da chave)
    blacklist_patterns: List[str] = field(default_factory=lambda: [r"^emAlta", r"^lat\d+", r"^lat\d+BTC"])
    blacklist_keys: List[str] = field(default_factory=list)
    passthrough_inside: List[str] = field(default_factory=lambda: ["type", "timestamp"])

    # LABEL-AWARE (ALVO)
    lucro_field: str = "lucro"                      # nome do campo do alvo (ex.: "variacao")
    lucro_zero_eps: float = 1e-3                    # |alvo| <= eps => bin "zero"
    keep_per_bin: Dict[str, int] = field(default_factory=lambda: {"neg": 2, "zero": 1, "pos": 2})

    # GAP TEMPORAL mínimo (em segundos) dentro do mesmo (bucket, bin)
    min_time_gap_seconds: Optional[int] = None      # ex.: 1800 (30min) ou None

@dataclass
class Stage2Config:
    enabled: bool = True
    normalize: Literal["none", "zscore", "robust"] = "zscore"
    metric: Literal["euclidean", "cosine"] = "euclidean"
    threshold: float = 2.0
    max_checked: Optional[int] = None               # limite de comparações para acelerar (None = sem limite)

    # guarda baseada no resultado (não descartar se outcome diverge)
    outcome_guard_enabled: bool = True
    lucro_field: str = "lucro"
    delta_lucro_min: float = 0.003                  # τ: diferença mínima no alvo para manter
    keep_if_opposite_sign: bool = True              # manter se sinais do alvo forem opostos

    # diagnóstico: número de pares para amostrar estatísticas de distância
    diag_pairs_sample: int = 2000

    # >>> NOVO: pisos de retenção por classe (fracao do que sobrou no Stage-1)
    min_fraction: Optional[Dict[str, float]] = None   # ex.: {"zero": 0.10, "pos": 0.95}
    # estratégia para repor: "random" ou "time_spread"
    retain_sampling: Literal["random", "time_spread"] = "random"

@dataclass
class CuratorConfig:
    features_container_key: Optional[str] = "entrada"
    ignore_keys: List[str] = field(default_factory=lambda: ["saida"])
    # None => inferir automaticamente (numéricos dentro de 'entrada' exceto booleans/blacklist)
    feature_whitelist: Optional[List[str]] = None

    stage1: Stage1Config = Stage1Config()
    stage2: Stage2Config = Stage2Config()

# ---------------- Classe principal ----------------

class DatasetCurator:
    def __init__(self, cfg: CuratorConfig):
        self.cfg = cfg
        self.report: Dict[str, Any] = {
            "counts": {},
            "stage1": {"kept": 0, "removed": 0, "buckets": 0, "kept_per_bin": {"neg": 0, "zero": 0, "pos": 0}},
            "stage2": {"kept": 0, "removed": 0, "threshold": cfg.stage2.threshold, "metric": cfg.stage2.metric},
            "by_symbol": {},
            "diagnostics": {}
        }

    # ---------- API ----------
    def curate(self, data: DataLike) -> DataLike:
        fmt = "list" if isinstance(data, list) else "dict"
        rows = data if isinstance(data, list) else list(data.values())
        self.report["counts"]["input_rows"] = len(rows)

        # Captura snapshot "antes" do Stage 1
        lf = self.cfg.stage1.lucro_field
        eps = self.cfg.stage1.lucro_zero_eps
        snap_input = self._count_bins(rows, lucro_field=lf, eps=eps)

        feats_all = self._infer_features(rows)
        self.report["counts"]["features_used"] = len(feats_all)

        kept_stage1, buckets_info, kept_bin_counters = self._stage1_round_hash_label_aware(rows, feats_all)
        self.report["stage1"]["buckets"] = len(buckets_info)
        self.report["stage1"]["kept"] = len(kept_stage1)
        self.report["stage1"]["removed"] = len(rows) - len(kept_stage1)
        self.report["stage1"]["kept_per_bin"] = kept_bin_counters

        # Captura snapshot após Stage 1
        snap_after_s1 = self._count_bins(kept_stage1, lucro_field=lf, eps=eps)

        if self.cfg.stage2.enabled and len(kept_stage1) > 1:
            kept_stage2 = self._stage2_distance_prune_with_outcome_guard(kept_stage1, feats_all)
        else:
            kept_stage2 = kept_stage1

        # >>> NOVO: garantir pisos por classe (fracao do Stage-1)
        kept_stage2 = self._enforce_min_class_retention(
            kept_after_s2=kept_stage2,
            kept_after_s1=kept_stage1
        )

        # Captura snapshot após Stage 2
        snap_after_s2 = self._count_bins(kept_stage2, lucro_field=lf, eps=eps)

        self.report["stage2"]["kept"] = len(kept_stage2)
        self.report["stage2"]["removed"] = len(kept_stage1) - len(kept_stage2)

        # distribuição por símbolo
        by_sym = {}
        for r in kept_stage2:
            s = str(r.get("symbol", ""))
            by_sym[s] = by_sym.get(s, 0) + 1
        self.report["by_symbol"] = dict(sorted(by_sym.items(), key=lambda kv: (-kv[1], kv[0])))

        self.report["counts"]["output_rows"] = len(kept_stage2)
        self.report["counts"]["total_removed"] = len(rows) - len(kept_stage2)
        self.report["counts"]["removed_pct"] = 0.0 if not rows else (len(rows) - len(kept_stage2)) / len(rows)

        # deltas e retenções
        ret_s1 = self._retention(snap_input["counts"], snap_after_s1["counts"])
        ret_s2 = self._retention(snap_input["counts"], snap_after_s2["counts"])

        pos_ratio_in  = self._pos_neg_ratio(snap_input["counts"])
        pos_ratio_out = self._pos_neg_ratio(snap_after_s2["counts"])

        delta_pos_pp  = 100.0*(snap_after_s2["pct"]["pos"]  - snap_input["pct"]["pos"])
        delta_neg_pp  = 100.0*(snap_after_s2["pct"]["neg"]  - snap_input["pct"]["neg"])
        delta_zero_pp = 100.0*(snap_after_s2["pct"]["zero"] - snap_input["pct"]["zero"])

        removed_s1 = {
            k: snap_input["counts"][k] - snap_after_s1["counts"][k] for k in ("neg","zero","pos")
        }
        removed_s2 = {
            k: snap_after_s1["counts"][k] - snap_after_s2["counts"][k] for k in ("neg","zero","pos")
        }

        self.report["targets_overview"] = {
            "input":       snap_input,       # antes
            "after_s1":    snap_after_s1,    # após Stage 1
            "after_s2":    snap_after_s2,    # final
            "removed": {
                "stage1": removed_s1,
                "stage2": removed_s2,
                "total":  {k: removed_s1[k] + removed_s2[k] for k in ("neg","zero","pos")}
            },
            "retention_vs_input": {
                "after_s1": ret_s1,          # proporção mantida por classe (vs input)
                "after_s2": ret_s2
            },
            "balance": {
                "pos_neg_ratio_in":  pos_ratio_in,
                "pos_neg_ratio_out": pos_ratio_out,
                "delta_pos_pp":  delta_pos_pp,   # variação em pontos percentuais
                "delta_neg_pp":  delta_neg_pp,
                "delta_zero_pp": delta_zero_pp
            }
        }

        return kept_stage2 if fmt == "list" else self._to_dict_like(kept_stage2, data)

    # ---------- Utils ----------
    def _to_dict_like(self, rows: List[Dict[str, Any]], template: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        out = {}
        for k, r in zip(template.keys(), rows):
            out[k] = r
        return out

    def _fd(self, r: Dict[str, Any]) -> Dict[str, Any]:
        key = self.cfg.features_container_key
        return r if key is None else r.get(key, {})

    def _infer_features(self, rows: List[Dict[str, Any]]) -> List[str]:
        # whitelist explícita?
        if self.cfg.feature_whitelist:
            return list(self.cfg.feature_whitelist)

        s1 = self.cfg.stage1
        feats = set()
        for r in rows:
            d = self._fd(r)
            for k, v in d.items():
                if k in s1.passthrough_inside or self._is_blacklisted(k, s1):
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    feats.add(k)
        # remove boolean-like {0,1}
        keep = []
        for f in sorted(feats):
            vals = [self._fd(r).get(f, 0.0) for r in rows]
            uniq = {float(v) for v in vals}
            if uniq.issubset({0.0, 1.0}):
                continue
            keep.append(f)
        return keep

    def _is_blacklisted(self, name: str, s1: Stage1Config) -> bool:
        if name in s1.blacklist_keys:
            return True
        return any(re.search(p, name) for p in s1.blacklist_patterns)

    def _lucro_bin(self, y: float, eps: float) -> str:
        if y > eps:   return "pos"
        if y < -eps:  return "neg"
        return "zero"

    def _timestamp_s(self, r: Dict[str, Any]) -> Optional[int]:
        ts = self._fd(r).get("timestamp", None)
        if ts is None: return None
        try:
            return int(ts // 1000)  # ms -> s
        except Exception:
            return None


    def _bin_label(self, y: float, eps: float) -> str:
        if y > eps:   return "pos"
        if y < -eps:  return "neg"
        return "zero"

    def _count_bins(self, rows, lucro_field: str, eps: float):
        res = {"neg": 0, "zero": 0, "pos": 0}
        for r in rows:
            y = float(r.get(lucro_field, 0.0))
            res[self._bin_label(y, eps)] += 1
        total = sum(res.values()) or 1
        pct = {k: res[k]/total for k in res}
        return {"counts": res, "pct": pct, "total": total}

    def _retention(self, before_counts: dict, after_counts: dict):
        # ambos no formato {"neg":N,...}
        ret = {}
        for k in ("neg","zero","pos"):
            b = before_counts.get(k, 0)
            a = after_counts.get(k, 0)
            ret[k] = 0.0 if b == 0 else a / b
        return ret

    def _pos_neg_ratio(self, counts: dict) -> float:
        neg = counts.get("neg", 0)
        pos = counts.get("pos", 0)
        return float("inf") if neg == 0 else pos / neg

    # ---------- Stage 1: Round/Hash label-aware ----------
    def _stage1_round_hash_label_aware(self, rows: List[Dict[str, Any]], feats_all: List[str]):
        s1 = self.cfg.stage1
        dec = s1.decimals
        top_keys = s1.groupby_keys_top
        keep_per_bin = s1.keep_per_bin
        eps = s1.lucro_zero_eps
        tgap = s1.min_time_gap_seconds

        # quais features usar PARA A CHAVE?
        use_feats = s1.feature_subset if (s1.feature_subset and len(s1.feature_subset) > 0) else feats_all

        # z-score para hash (opcional)
        mu, sd = None, None
        if s1.use_zscore_for_hash:
            mu = {}
            sd = {}
            for f in use_feats:
                arr = np.array([self._fd(r).get(f, 0.0) for r in rows], dtype=float)
                m = float(np.nanmean(arr))
                s = float(np.nanstd(arr))
                mu[f] = m
                sd[f] = (s if s != 0.0 else 1.0)

        seen_counts: Dict[Tuple[str, str], int] = {}   # (bucket_key, bin) -> count
        last_time: Dict[Tuple[str, str], int] = {}     # (bucket_key, bin) -> last kept timestamp (s)
        buckets_info: Dict[str, int] = {}
        kept: List[Dict[str, Any]] = []
        kept_bins_counter = {"neg": 0, "zero": 0, "pos": 0}

        bar_width = 50
        total_rows = len(rows)
        for idx, r in enumerate(rows):
            if idx % max(1, total_rows // bar_width) == 0:
                scaled = int((idx / total_rows) * bar_width)
                print_dots('🔷 Stage1', count=scaled, max_dots=bar_width, extra=f"{idx}/{total_rows}")
            d = self._fd(r)
            # top group (ex.: symbol, tipo)
            top_vals = tuple(str(r.get(k, "")) for k in top_keys)

            # vetor arredondado (com ou sem z-score)
            rounded = []
            for f in use_feats:
                v = d.get(f, 0.0)
                if not isinstance(v, (int, float)) or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                    v = 0.0
                v = float(v)
                if mu is not None:  # z-score
                    v = (v - mu[f]) / sd[f]
                rounded.append(round(v, dec))

            # chave do bucket
            key_tuple = (top_vals, tuple(rounded))
            bucket_key = hashlib.sha1(repr(key_tuple).encode("utf-8")).hexdigest()
            buckets_info[bucket_key] = buckets_info.get(bucket_key, 0) + 1

            # bin do alvo
            y = float(r.get(s1.lucro_field, 0.0))
            bin_name = self._lucro_bin(y, eps)

            # cota por bin
            cap = keep_per_bin.get(bin_name, 0)
            current = seen_counts.get((bucket_key, bin_name), 0)
            if current >= cap:
                continue

            # gap temporal mínimo por (bucket, bin)
            if tgap is not None and tgap > 0:
                ts = self._timestamp_s(r)
                if ts is not None:
                    last = last_time.get((bucket_key, bin_name), None)
                    if last is not None and (ts - last) < tgap:
                        continue
                    last_time[(bucket_key, bin_name)] = ts

            kept.append(r)
            seen_counts[(bucket_key, bin_name)] = current + 1
            kept_bins_counter[bin_name] = kept_bins_counter.get(bin_name, 0) + 1

        # Finaliza barra Stage1
        print_dots('🔷 Stage1', count=bar_width, max_dots=bar_width, extra=f"{total_rows}/{total_rows}")

        # diagnóstico de buckets
        sizes = list(buckets_info.values())
        if sizes:
            hist = {
                "total_buckets": int(len(sizes)),
                "mean_bucket_size": float(np.mean(sizes)),
                "p95_bucket_size": int(np.percentile(sizes, 95)),
                "buckets_gt1": int(sum(1 for s in sizes if s > 1))
            }
            self.report["diagnostics"]["stage1_bucket_sizes"] = hist

        return kept, buckets_info, kept_bins_counter

    # ---------- Stage 2: distância + guarda de outcome ----------
    def _stage2_distance_prune_with_outcome_guard(self, rows: List[Dict[str, Any]], feats_all: List[str]) -> List[Dict[str, Any]]:
        cfg2 = self.cfg.stage2

        # matriz de features (usa TODAS as inferidas para a distância — ou whitelist, se fornecida na CuratorConfig)
        feats = feats_all
        X = np.array([[self._fd(r).get(f, 0.0) for f in feats] for r in rows], dtype=float)

        # normalização
        if cfg2.normalize == "zscore":
            mu = np.nanmean(X, axis=0)
            sd = np.nanstd(X, axis=0)
            sd[sd == 0] = 1.0
            X = (X - mu) / sd
        elif cfg2.normalize == "robust":
            q1 = np.nanpercentile(X, 25, axis=0)
            q3 = np.nanpercentile(X, 75, axis=0)
            iqr = q3 - q1
            iqr[iqr == 0] = 1.0
            X = (X - q1) / iqr
        # none -> usa como está

        # diagnóstico de distâncias (amostra)
        self._diagnose_pair_dists(X)

        kept_idx: List[int] = []
        checked = 0
        thresh = cfg2.threshold
        metric = cfg2.metric

        def _closest_idx(i: int, kept_indices: List[int]) -> Tuple[int, float]:
            if metric == "euclidean":
                dists = np.linalg.norm(X[kept_indices] - X[i], axis=1)
            else:
                xi = X[i] / (np.linalg.norm(X[i]) + 1e-12)
                K = X[kept_indices]
                K = K / (np.linalg.norm(K, axis=1, keepdims=True) + 1e-12)
                dists = 1.0 - (K @ xi)
            j_local = int(np.argmin(dists))
            return kept_indices[j_local], float(dists[j_local])

        bar_width_s2 = 50
        total_samples = X.shape[0]
        for i in range(X.shape[0]):
            if i % max(1, total_samples // bar_width_s2) == 0:
                scaled = int((i / total_samples) * bar_width_s2)
                print_dots('🔶 Stage2', count=scaled, max_dots=bar_width_s2, extra=f"{i}/{total_samples}")
            accept = True
            if kept_idx:
                j, dmin = _closest_idx(i, kept_idx)
                if dmin < thresh:
                    # outcome guard
                    if cfg2.outcome_guard_enabled:
                        li = float(rows[i].get(cfg2.lucro_field, 0.0))
                        lj = float(rows[j].get(cfg2.lucro_field, 0.0))
                        opposite = ((li > 0) != (lj > 0))
                        far_outcome = (abs(li - lj) >= cfg2.delta_lucro_min)
                        if cfg2.keep_if_opposite_sign and opposite:
                            accept = True
                        elif far_outcome:
                            accept = True
                        else:
                            accept = False
                    else:
                        accept = False
                checked += len(kept_idx)
                if self.cfg.stage2.max_checked and checked >= self.cfg.stage2.max_checked:
                    accept = True
            if accept:
                kept_idx.append(i)

        # Finaliza barra Stage2
        print_dots('🔶 Stage2', count=bar_width_s2, max_dots=bar_width_s2, extra=f"{total_samples}/{total_samples}")

        kept = [rows[i] for i in kept_idx]
        return kept

    # ---------- Diagnóstico de distâncias ----------
    def _diagnose_pair_dists(self, X: np.ndarray):
        n = X.shape[0]
        if n < 3:
            return
        m = min(self.cfg.stage2.diag_pairs_sample, n * (n - 1) // 2)
        if m <= 0:
            return

        rng = np.random.default_rng(42)
        dvals = []
        metric = self.cfg.stage2.metric

        # amostra simples por pares aleatórios
        cnt = 0
        while cnt < m:
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n))
            if i == j:
                continue
            if metric == "euclidean":
                d = float(np.linalg.norm(X[i] - X[j]))
            else:
                xi = X[i] / (np.linalg.norm(X[i]) + 1e-12)
                xj = X[j] / (np.linalg.norm(X[j]) + 1e-12)
                d = float(1.0 - (xi @ xj))
            dvals.append(d)
            cnt += 1

        if dvals:
            self.report["diagnostics"]["stage2_pair_dists"] = {
                "pair_dist_mean": float(np.mean(dvals)),
                "pair_dist_p50": float(np.percentile(dvals, 50)),
                "pair_dist_p10": float(np.percentile(dvals, 10)),
                "pair_dist_p90": float(np.percentile(dvals, 90)),
                "samples": int(len(dvals))
            }

    # ---------- Retenção por classe ----------
    def _enforce_min_class_retention(
        self,
        kept_after_s2: List[Dict[str, Any]],
        kept_after_s1: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        cfg2 = self.cfg.stage2
        if not cfg2.min_fraction:
            return kept_after_s2

        lf  = cfg2.lucro_field
        eps = self.cfg.stage1.lucro_zero_eps  # mesmo eps de binagem

        # contagens por classe após S1 e após S2
        def _bin(y: float) -> str:
            return "pos" if y > eps else ("neg" if y < -eps else "zero")

        after_s1_counts = {"neg":0,"zero":0,"pos":0}
        for r in kept_after_s1:
            after_s1_counts[_bin(float(r.get(lf,0.0)))] += 1

        after_s2_counts = {"neg":0,"zero":0,"pos":0}
        for r in kept_after_s2:
            after_s2_counts[_bin(float(r.get(lf,0.0)))] += 1

        # índice rápido para saber quem já está dentro
        in_set = {id(r) for r in kept_after_s2}

        # candidatos por classe (o que ficou no S1 mas saiu no S2)
        candidates_by_bin = {"neg":[], "zero":[], "pos":[]}
        for r in kept_after_s1:
            if id(r) in in_set: 
                continue
            b = _bin(float(r.get(lf,0.0)))
            candidates_by_bin[b].append(r)

        # função de seleção
        def pick(cands: List[Dict[str,Any]], need: int) -> List[Dict[str,Any]]:
            if need <= 0 or not cands:
                return []
            if cfg2.retain_sampling == "time_spread":
                # ordena por timestamp e pega espaçado
                def _ts(row):
                    ts = self._fd(row).get("timestamp", None)
                    try:
                        return int(ts) if ts is not None else 0
                    except Exception:
                        return 0
                cands_sorted = sorted(cands, key=_ts)
                if need >= len(cands_sorted):
                    return cands_sorted
                step = len(cands_sorted) / need
                idxs = [int(i*step) for i in range(need)]
                return [cands_sorted[i] for i in idxs]
            else:
                rng = np.random.default_rng(42)
                if need >= len(cands):
                    return list(cands)
                idxs = rng.choice(len(cands), size=need, replace=False)
                return [cands[i] for i in idxs]

        # calcula pisos e repõe
        out = list(kept_after_s2)
        for b, frac in cfg2.min_fraction.items():
            base = after_s1_counts.get(b, 0)  # piso é fração do que SOBROU no S1
            floor_needed = int(math.ceil(frac * base))
            have = after_s2_counts.get(b, 0)
            need = max(0, floor_needed - have)
            if need > 0:
                add = pick(candidates_by_bin.get(b, []), need)
                out.extend(add)
                after_s2_counts[b] += len(add)

        return out