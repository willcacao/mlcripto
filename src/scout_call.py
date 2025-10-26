from curator.scout_inline import run_pre_curation_scout, apply_caps, ScoutConfig
from load_data_mysql import load_data_mysql, load_data_mysql_teste
import pandas as pd

features = ['volume1c','bandwidth1c','atr1c','signal1c','mm20_1c','force15m9']


dados = load_data_mysql(1735689600000, 1748649600000)
dados_df = pd.DataFrame(dados)

# Extrair features do campo 'entrada' e combinar com timestamp, symbol, porcentagemVariacao
entrada_features = pd.DataFrame(dados_df["entrada"].tolist())
dados_pd = pd.concat([
    dados_df[["timestamp", "symbol", "porcentagemVariacao"]].reset_index(drop=True),
    entrada_features.reset_index(drop=True)
], axis=1)

dados_teste = load_data_mysql_teste(1748649600000, 1751241600000)
dados_teste_df = pd.DataFrame(dados_teste)

# Extrair features do campo 'entrada' e combinar com timestamp, symbol, porcentagemVariacao
entrada_features_teste = pd.DataFrame(dados_teste_df["entrada"].tolist())
dados_teste_pd = pd.concat([
    dados_teste_df[["timestamp", "symbol", "porcentagemVariacao"]].reset_index(drop=True),
    entrada_features_teste.reset_index(drop=True)
], axis=1)

# 1) escolha as features que vão pro modelo/curadoria

# 2) rode o scout direto com seus DataFrames
out = run_pre_curation_scout(dados_pd, dados_teste_pd, features,
                             cfg=ScoutConfig(target_pos_neg_ratio=2.4))

import json

def default_json(obj):
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, set):
        return list(obj)
    return str(obj)



print(json.dumps(out, default=default_json, indent=2, ensure_ascii=False))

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