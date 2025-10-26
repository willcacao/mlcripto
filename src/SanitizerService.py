from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Optional, Literal, Union
import numpy as np, re, math, sys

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

@dataclass
class OutlierRule:
    mode: Literal["percentile","clip","none"] = "percentile"
    pct: Tuple[float, float] = (0.5, 99.5)            # percentis globais
    clip_bounds: Dict[str, Tuple[float,float]] = field(default_factory=dict)

@dataclass
class SanitizerConfig:
    features_container_key: Optional[str] = "entrada"
    ignore_keys: List[str] = field(default_factory=lambda: ["saida"])
    passthrough_keys_inside: List[str] = field(default_factory=lambda: ["type","timestamp"])

    # Exclusões
    blacklist_keys: List[str] = field(default_factory=list)         # nomes exatos
    blacklist_patterns: List[str] = field(default_factory=lambda: [ # regex
        r"^emAlta", r"^lat\d+", r"^lat\d+BTC"
    ])

    outliers: OutlierRule = OutlierRule()

class DataSanitizer:
    def __init__(self, cfg: SanitizerConfig):
        self.cfg = cfg
        self.report: Dict[str, Any] = {"outliers": {}, "skipped": {"booleans": [], "blacklist": []}, "counts": {}}

    def sanitize(self, data: DataLike) -> DataLike:
        fmt = "list" if isinstance(data, list) else "dict"
        rows = data if isinstance(data, list) else list(data.values())
        self.report["counts"]["input_rows"] = len(rows)

        # Failsafe básico só em 'entrada'
        bar_width = 50
        total_rows = len(rows)
        for idx, r in enumerate(rows):
            if idx % max(1, total_rows // bar_width) == 0:
                scaled = int((idx / total_rows) * bar_width)
                print_dots('🔧 Failsafe', count=scaled, max_dots=bar_width, extra=f"{idx}/{total_rows}")
            feats = self._feats(r)
            self._failsafe_basic(feats)
        print_dots('🔧 Failsafe', count=bar_width, max_dots=bar_width, extra=f"{total_rows}/{total_rows}")

        features = self._infer_features(rows)
        self.report["counts"]["features"] = len(features)

        # OUTLIERS
        self._handle_outliers(rows, features)

        # reforço final failsafe
        for r in rows:
            feats = self._feats(r)
            self._failsafe_basic(feats)

        return rows if fmt == "list" else {k: v for k, v in zip(data.keys(), rows)}

    # --- helpers ---
    def _feats(self, r: Dict[str, Any]) -> Dict[str, Any]:
        key = self.cfg.features_container_key
        return r if key is None else r.get(key, {})

    def _failsafe_basic(self, feats: Dict[str, Any]):
        feats
        for k, v in list(feats.items()):
            if v is None:
                feats[k] = 0.0
            elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                feats[k] = 0.0
            elif isinstance(v, str) and v.lower() in ("nan","inf","-inf","none","null",""):
                feats[k] = 0.0

    def _is_blacklisted(self, name: str) -> bool:
        if name in self.cfg.blacklist_keys:
            return True
        return any(re.search(p, name) for p in self.cfg.blacklist_patterns)

    def _infer_features(self, rows: List[Dict[str, Any]]) -> List[str]:
        feats_all = set()
        for r in rows:
            d = self._feats(r)
            for k, v in d.items():
                if k in self.cfg.passthrough_keys_inside: 
                    continue
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    continue
                feats_all.add(k)

        # remove blacklisted e boolean-like {0,1}
        booleans, blacklisted = set(), set()
        keep = []
        for f in sorted(feats_all):
            if self._is_blacklisted(f):
                blacklisted.add(f); continue
            # testa se é praticamente booleana
            vals = [self._feats(r).get(f, 0.0) for r in rows]
            uniq = {float(v) for v in vals}
            if uniq.issubset({0.0, 1.0}):
                booleans.add(f); continue
            keep.append(f)

        self.report["skipped"]["booleans"] = sorted(booleans)
        self.report["skipped"]["blacklist"] = sorted(blacklisted)
        return keep

    def _handle_outliers(self, rows: List[Dict[str, Any]], feats: List[str]):
        rule = self.cfg.outliers
        if rule.mode == "none": 
            return

        # arrays
        arrs = {f: np.array([self._feats(r).get(f, 0.0) for r in rows], dtype=float) for f in feats}

        if rule.mode == "percentile":
            lo_pct, hi_pct = rule.pct
            bar_width_out = 50
            total_feats = len(arrs)
            for feat_idx, (f, a) in enumerate(arrs.items()):
                if feat_idx % max(1, total_feats // bar_width_out) == 0:
                    scaled = int((feat_idx / total_feats) * bar_width_out)
                    print_dots('📊 Outliers', count=scaled, max_dots=bar_width_out, extra=f"{feat_idx}/{total_feats}")
                lo, hi = np.percentile(a, [lo_pct, hi_pct])
                lo_f, hi_f = rule.clip_bounds.get(f, (lo, hi))
                clipped = np.clip(a, lo_f, hi_f)
                low_mask  = a < lo_f
                high_mask = a > hi_f
                self.report["outliers"][f] = {
                    "mode": "percentile",
                    "lo": float(lo_f),
                    "hi": float(hi_f),
                    "clipped_low": int(low_mask.sum()),
                    "clipped_high": int(high_mask.sum()),
                    "total": len(a)
                }
                for i, r in enumerate(rows):
                    self._feats(r)[f] = float(clipped[i])
            print_dots('📊 Outliers', count=bar_width_out, max_dots=bar_width_out, extra=f"{total_feats}/{total_feats}")

        elif rule.mode == "clip":
            bar_width_clip = 50
            total_feats_clip = len(arrs)
            for feat_idx, (f, a) in enumerate(arrs.items()):
                if feat_idx % max(1, total_feats_clip // bar_width_clip) == 0:
                    scaled = int((feat_idx / total_feats_clip) * bar_width_clip)
                    print_dots('📊 Clipping', count=scaled, max_dots=bar_width_clip, extra=f"{feat_idx}/{total_feats_clip}")
                if f in rule.clip_bounds:
                    lo_f, hi_f = rule.clip_bounds[f]
                    clipped = np.clip(a, lo_f, hi_f)
                    self.report["outliers"][f] = {"mode": "clip", "lo": float(lo_f), "hi": float(hi_f)}
                    for i, r in enumerate(rows):
                        self._feats(r)[f] = float(clipped[i])
            print_dots('📊 Clipping', count=bar_width_clip, max_dots=bar_width_clip, extra=f"{total_feats_clip}/{total_feats_clip}")