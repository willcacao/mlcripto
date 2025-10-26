
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# Opcional: se você tiver as classes CuratorConfig/Stage1Config/Stage2Config, você pode adaptar este loader.
# Aqui retorno um dicionário "cfg" pronto para uso no seu pipeline.

def load_curation_plan(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    cfg = {
        "features_container_key": "entrada",
        "ignore_keys": ["saida"],
        "feature_whitelist": None,  # pode ser setado para anchors+selecionadas no runtime
        "stage1": {
            "decimals": plan["stage1"].get("decimals", 0),
            "groupby_keys_top": plan["stage1"].get("groupby_keys_top", ["symbol"]),
            "use_zscore_for_hash": plan["stage1"].get("use_zscore_for_hash", True),
            "feature_subset": plan["stage1"]["feature_subset"],  # estrutura com anchors/tiers
            "keep_per_bin": plan["stage1"]["keep_per_bin"],
            "lucro_field": plan["stage1"].get("lucro_field", "porcentagemVariacao"),
            "lucro_zero_eps": plan["stage1"].get("lucro_zero_eps", 1e-3),
            "min_time_gap_seconds": plan["stage1"].get("min_time_gap_seconds", 1800)
        },
        "stage2": {
            "enabled": plan["stage2"].get("enabled", True),
            "normalize": plan["stage2"].get("normalize", "zscore"),
            "metric": plan["stage2"].get("metric", "euclidean"),
            "threshold": plan["stage2"].get("threshold", 12.0),
            "outcome_guard_enabled": plan["stage2"].get("outcome_guard_enabled", True),
            "lucro_field": plan["stage1"].get("lucro_field", "porcentagemVariacao"),  # mantemos alinhado
            "delta_lucro_min": plan["stage2"].get("delta_lucro_min", 0.003),
            "keep_if_opposite_sign": plan["stage2"].get("keep_if_opposite_sign", True),
            "retain_sampling": plan["stage2"].get("retain_sampling", "time_spread"),
            "min_fraction": plan["stage2"].get("min_fraction", {"zero": 0.10, "pos": 0.95})
        },
        "outliers": plan.get("outliers", {}),
        "diagnostics": plan.get("diagnostics", {}),
        "meta": plan.get("meta", {})
    }
    return cfg
