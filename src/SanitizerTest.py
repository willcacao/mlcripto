# parte de testes

# Ex.: cada linha é um dict com sub-dicts: {"entrada": {...}, "saida": {...}}
import pandas as pd
def flatten(df_like):
    # Se vier lista de dicts:
    if isinstance(df_like, list):
        df = pd.json_normalize(df_like)
    else:
        df = pd.json_normalize(df_like.to_dict(orient="records"))
    # Opcional: renomear “entrada.volume1c” -> “volume1c”
    df.columns = [c.split('.', 1)[1] if c.startswith('entrada.') else c for c in df.columns]
    # Remover qualquer “saida.*” (target/leak)
    df = df[[c for c in df.columns if not c.startswith('saida.')]]
    return df


import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

def comparar_distribuicoes(train_df, future_df, features, top_n=20):
    """
    Compara a distribuição das features entre treino e mês seguinte,
    sem aplicar nenhum tipo de normalização.
    """
    # Garante que só comparamos colunas presentes nas duas bases
    features = [f for f in features if f in train_df.columns and f in future_df.columns]

    train = train_df[features].replace([np.inf, -np.inf], np.nan).dropna()
    future = future_df[features].replace([np.inf, -np.inf], np.nan).dropna()

    linhas = []
    for f in features:
        ks_p = ks_2samp(train[f], future[f]).pvalue  # quanto menor, mais diferente
        mean_diff = abs(train[f].mean() - future[f].mean())
        std_diff  = abs(train[f].std(ddof=0) - future[f].std(ddof=0))
        linhas.append({
            "feature": f,
            "ks_pvalue": ks_p,
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "train_mean": train[f].mean(),
            "future_mean": future[f].mean(),
            "train_std": train[f].std(ddof=0),
            "future_std": future[f].std(ddof=0)
        })

    df = pd.DataFrame(linhas)
    return df.sort_values("ks_pvalue").head(top_n)    

# fim dos testes



dados_check_treino = flatten(dados);
# Filtrar apenas as colunas de interesse na mesma ordem definida em target_indicadores
missing_cols = [c for c in target_indicadores if c not in dados_check_treino.columns]
if missing_cols:
    print(f"⚠️ Colunas ausentes em dados_check: {missing_cols}")
dados_check_treino_limpos = dados_check_treino[[c for c in target_indicadores if c in dados_check_treino.columns]]
print(dados_check_treino_limpos.head())


dados_teste = curator(dados=dados_teste,sub=1,pos=pos,neg=neg,zero=zero)
dados_teste = sanitizer(dados_teste)

dados_check_teste = flatten(dados_teste);
# Filtrar apenas as colunas de interesse na mesma ordem definida em target_indicadores
missing_cols = [c for c in target_indicadores if c not in dados_check_teste.columns]
if missing_cols:
    print(f"⚠️ Colunas ausentes em dados_check: {missing_cols}")
dados_check_teste_limpos = dados_check_teste[[c for c in target_indicadores if c in dados_check_teste.columns]]
print(dados_check_teste_limpos.head())


resultado_teste = comparar_distribuicoes(dados_check_treino_limpos, dados_check_teste_limpos, target_indicadores, top_n=20);
print(resultado_teste)

