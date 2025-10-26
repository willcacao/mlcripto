from .scout_inline import run_pre_curation_scout, apply_caps, ScoutConfig
from ..load_data_mysql import load_data_mysql, load_data_mysql_teste
dados = load_data_mysql(1735689600000, 1748649600000);
dados_teste = load_data_mysql_teste(1748649600000, 1751241600000);

# 1) escolha as features que vão pro modelo/curadoria
features = ['volume1c','bandwidth1c','atr1c','signal1c','mm20_1c','force15m9']

# 2) rode o scout direto com seus DataFrames
out = run_pre_curation_scout(dados, dados_teste, features,
                             cfg=ScoutConfig(target_pos_neg_ratio=2.4))

print(out)

# # 3) plugue as sugestões no seu CuratorConfig
# cfg.stage1.keep_per_bin = out["suggested_keep_per_bin"]
# cfg.stage1.feature_subset = out["top_drift_features"] or features  # pode usar top_drift p/ “poda” inicial
# caps = out["suggested_outlier_caps"]

# # 4) winsorize (mesma regra) antes de treinar/avaliar
# train_df = apply_caps(train_df, caps)
# future_df = apply_caps(future_df, caps)

# # 5) siga normal com sua curadoria e treino
# curated_train = run_curator(train_df, cfg)
# model.fit(curated_train[cfg.stage1.feature_subset], (curated_train["porcentagemVariacao"]>0).astype(int))