from SanitizerService import SanitizerConfig, OutlierRule, DataSanitizer
from SanitizerCurator import CuratorConfig, Stage1Config, Stage2Config, DatasetCurator
import json
from collections.abc import Mapping
from typing import Iterable, List

def construir_sequencias(indicadores: Iterable[str], init: int) -> List[List[str]]:
    """
    Gera sequências cumulativas de indicadores a partir de um tamanho inicial (init).
    - indicadores: sequência ordenada (lista/tupla) ou dict (usa a ordem das chaves).
    - init: quantidade inicial de indicadores na primeira sequência.
    Retorna: lista de listas.
    """
    # Aceita dict preservando a ordem das chaves
    if isinstance(indicadores, Mapping):
        ordem = list(indicadores.keys())
    else:
        ordem = list(indicadores)

    n = len(ordem)
    if not 1 <= init <= n:
        raise ValueError(f"init deve estar entre 1 e {n}, recebido: {init}")

    # Ex.: init=2 -> [ordem[:2], ordem[:3], ..., ordem[:n]]
    return [ordem[:k] for k in range(init, n + 1)]


def sanitizer(dados):

    print("--------------------------------")
    print("Sanitizer")
    print("--------------------------------")

    cfg = SanitizerConfig(
        features_container_key="entrada",
        # ignore_keys=["saida"],
        # Blacklist: chaves ou padrões que NÃO devem receber outlier
        blacklist_keys=[
            "force5m20", # mm20
            "force15m20",
            "force30m20",
            "force5m9", # mm9
            "force15m9",
            "force30m9",
            "force5mBtc", # mm20 BTC
            "force15mBtc",
            "force30mBtc",
            "force5m9Btc", # mm9 BTC
            "force15m9Btc",
            "force30m9Btc",
            "mm9_1c", # mm9
            "mm20_1c", # mm20
            "mm50_1c", # mm50
            "mm20_1cBtc", # mm20 BTC
        ],  # exemplo: se quiser preservar médias sem clip
        blacklist_patterns=[r"^emAlta", r"^lat\d+", r"^lat\d+BTC"],

        outliers=OutlierRule(
            mode="percentile",
            pct=(0.2, 99.8),
            clip_bounds={
                # se quiser travar alguns campos conhecidos:
                "pb1c": (-0.5, 1.5),          # Percent B pode “sair” em extremos
                # "bandwidth1c": (0.0, 5.0),    # segurança contra explosão
            }
        )
    )

    san = DataSanitizer(cfg)
    dados = san.sanitize(dados)   # sua lista de trades
    relatorio_san = san.report                    # {outliers aplicados, pulados (bool/blacklist), contagens}

    # # print(json.dumps(relatorio_san, indent=2, ensure_ascii=False))
    return dados

def curator(dados=None,sub=1,pos=115,neg=30,zero=5,enabledStage2=False):

    print("--------------------------------")
    print("Curator")
    print("--------------------------------")

    # neg = round(pos * 0.263)
    # zero = round(pos * 0.052)

    # print(f"🔴 Neg : {neg}")
    # print(f"🔴 Zero : {zero}")
    # print(f"🔴 Pos : {pos}")

    cfg = CuratorConfig(
        features_container_key="entrada",
        ignore_keys=["saida"],

        stage1=Stage1Config(
            decimals=1,
            groupby_keys_top=["symbol"],
            feature_subset=None,              # ← usa TODAS as features inferidas
            use_zscore_for_hash=True,
            keep_per_bin={"neg":neg,"zero":zero,"pos":pos},
            lucro_field="porcentagemVariacao",              # ou "variacao"
            lucro_zero_eps=1e-3,
            min_time_gap_seconds=2600
        ),
        stage2=Stage2Config(
            enabled=enabledStage2,
            normalize="zscore",
            metric="euclidean",
            threshold=6.8,                    # ajuste prático p/ ~60–70 dims
            outcome_guard_enabled=True,
            lucro_field="porcentagemVariacao",
            delta_lucro_min=0.005,
            keep_if_opposite_sign=False,
            diag_pairs_sample=1000
        )
    )

        # •	Com 6.8 você está conservador (removeu ~3.1%).
        # •	Quer reduzir mais? Teste 5.0–5.5.
        # •	Quer preservar mais? Suba para 7.5–8.0.

    # subset = {}

    # subset[1] = ['volume1c', 'bandwidth1c', 'signal1c'] #
    # subset[2] = ['atr1c', 'adxBtc30m1c', 'mm20_1c' ] #
    # subset[3] = ['force15m9', 'estocasticoK6c', 'rsi_dist_peso_adx'] #
    # subset[4] = ['force30m9', 'mm50_1c', 'histograma1c'] #
    # subset[5] = ['atr6c', 'force30m9', 'rsi_dist_peso_adx'] 
    # subset[6] = ['volume1c', 'signal1c', 'atr1c', 'mm20_1c', 'force15m9', 'adxBtc30m1c', 'atr6c'] #

    # subset[6] = ['volume1c', 'adxBtc30m1c']
    # subset[7] = ['volume1c', 'atr6c'] #

    # subset[1] = ['volume1c'] 
    # subset[2] = ['volume1c',  'atr1c'] #
    # subset[3] = ['volume1c', 'bandwidth1c', 'signal1c'] #
    # subset[4] = ['volume1c', 'mm250_1c', 'signal1c', 'atr1c'] #
    # subset[5] = ['volume1c', 'signal1c', 'atr1c', 'mm50_1c', 'force15m9'] # , 'adxBtc30m1c', 'atr6c'
    # subset[6] = ['mm50_1c', 'signal1c', 'force15m9', 'force30m9', 'histograma1c', 'volume1c']
    # subset[6] = ['volume1c', 'atr1c', 'adxBtc30m1c'] #
    # subset[7] = ['mm20_6c', 'rsi_dist_peso_adx', 'rsi1c', 'volume6c']
    # # subset[1] = ['volume1c'] 
    # subset[8] = ['atr1c', 'adxBtc30m1c', 'mm20_1c' ] 
    # subset[9] = ['force15m9', 'estocasticoK6c', 'rsi_dist_peso_adx'] 
    # subset[6] = ['volume1c'] #
    # subset[5] = ['volume1c', 'bandwidth1c'] #
    # subset[5] = ['volume1c', 'atr1c', 'adxBtc30m1c'] #
    # subset[4] = ['volume1c', 'atr1c', 'adxBtc30m1c', 'signal1c'] #
    # subset[3] = ['volume1c', 'atr1c', 'adxBtc30m1c', 'signal1c', 'bandwidth1c'] #
    # subset[2] = ['volume1c', 'atr1c', 'adxBtc30m1c', 'signal1c', 'bandwidth1c', 'force15m9'] #
    # subset[1] = ['volume1c', 'atr1c', 'adxBtc30m1c', 'signal1c', 'bandwidth1c', 'force15m9', 'mm20_1c'] #


    # subset[1] = ['estocasticoK6c', 'mm50_1c', 'force15m9', 'force30m9', 'signal1c', 'histograma1c', 'volume1c', 'rsi_dist_peso_adx', 'volume6c', 'mm20_1c']
    # subset[2] = ['force5m9', 'volume1c', 'mm50_1c', 'force15m9', 'signal1c', 'force30m9', 'rsi_dist_peso_adx', 'histograma1c', 'volume6c']	
    # subset[3] = ['volume1c', 'rsi1c', 'volume6c', 'force30m9', 'mm50_1c', 'force15m9', 'signal1c', 'histograma1c', 'impulso_peso_adx']
    # subset[4] = ['bandwidth1c', 'mm50_1c', 'force15m9', 'signal1c', 'force30m9', 'histograma1c', 'volume1c', 'rsi_dist_peso_adx', 'volume6c', 'macd1c']	
    # subset[5] = ['lat15BTC', 'mm50_1c', 'force15m9', 'force30m9', 'signal1c', 'impulso_peso_adx', 'volume1c', 'histograma1c', 'rsi_dist_peso_adx']	
    # subset[6] = ['volume6c', 'mm50_1c', 'force15m9', 'volume1c', 'signal1c', 'force30m9', 'histograma1c', 'impulso_peso_adx']	
    # subset[4] = ["force15m9", "volume1c", "mm50_1c", "signal1c"]
    # subset[5] = ["force15m9", "volume1c", "mm50_1c", "signal1c", "rsi_dist_peso_adx",]
    # subset[6] = ['estocasticoK6c', 'mm50_1c', 'force15m9', 'force30m9', 'signal1c', 'histograma1c', 'volume1c', 'rsi_dist_peso_adx', 'volume6c', 'mm20_1c']
    indicadores2 = ["volume1c", "signal1c", "rsi1c", "atr1c", "mm50_1c", "force15m9", "force30m9", 
                    "histograma1c", "rsi_dist_peso_adx", "impulso_peso_adx", "volume6c",
                    "macd6c", "pb1c", "mm20_1c", "btc_vies_acelera", "force15m20", "macd1c",
                    "mm20_6c", "adxBtc30m_di3c", "lat20", 'adxBtc30m1c', 'atr6c',
                    'estocasticoK6c',]
    indicadores = [
        'volume1c',
        'rsi1c',
        'signal1c',
        'adxBtc30m1c',
        'bandwidth1c',
        'force15m9',
        'mm20_1c',
        'atr1c',
        'rsi6c',
    ]
    indicadores2 = ['volume1c', 'mm50_1c', 'atr1c', 'rsi1c', 'mm20_1c', 'signal1c', 'adxBtc30m1c', 'bandwidth1c']

        # 'rsi_dist_peso_adx'
        # 'volume6c',
        # 'impulso_peso_adx',
        # 'histograma1c',
        # 'macd1c',
        # 'lat15BTC',
        # 'lat10BTC',
        # 'lat20BTC',
        
    # ['estocasticoK6c', 'mm50_1c', 'force15m9', 'force30m9', 'signal1c', 'histograma1c', 'volume1c', 'rsi_dist_peso_adx', 'volume6c', 'mm20_1c']
        
    subset = construir_sequencias(indicadores, init=1)
    # print(subset)


    print(f"🔴 Subset: {subset[sub]}")

    cfg.stage1.feature_subset = subset[sub]  # ativa subset

    # >>> NOVO: pisos de retenção por classe (fracao do que sobrou no Stage-1)
    cfg.stage2.min_fraction = {"zero": 0.10} #, "pos": 0.95, "pos": 0.95
    cfg.stage2.retain_sampling = "time_spread"   # ou "random"

    # --------------------------------
    ## Preset A (moderado, euclidiana)
    cfg.stage1.decimals = 0
    cfg.stage1.feature_subset = subset[sub]
    cfg.stage1.use_zscore_for_hash = True
    # cfg.stage1.keep_per_bin = {"neg":neg,"zero":zero,"pos":pos}

    cfg.feature_whitelist = subset  # reduz dims para distância também

    cfg.stage2.normalize = "zscore"
    cfg.stage2.metric = "euclidean"
    cfg.stage2.threshold = 12      # comece no p10 ≈ 6.85

    # --------------------------------
    ## Preset B (agressivo, cosine)
    # cfg.stage1.decimals = 0
    # cfg.stage1.feature_subset = subset
    # cfg.stage1.use_zscore_for_hash = True
    # cfg.stage1.keep_per_bin = {"neg":1,"zero":0,"pos":1}

    # cfg.feature_whitelist = subset

    # cfg.stage2.normalize = "zscore"
    # cfg.stage2.metric = "cosine"
    # cfg.stage2.threshold = 0.3

    # --------------------------------
    ## Resumo dos passos que resolvem agora
    # 1) Distância só no subset
    cfg.feature_whitelist = subset[sub]

    # 2) Hash mais agregador
    # cfg.stage1.decimals = 0
    # cfg.stage1.feature_subset = subset
    # cfg.stage1.use_zscore_for_hash = True
    # cfg.stage1.groupby_keys_top = ["symbol","tipo"]
    # cfg.stage1.keep_per_bin = {"neg":1,"zero":0,"pos":1}  # opcional, mais forte

    # # 3) (opção A) Euclidiana
    # cfg.stage2.metric = "euclidean"
    # # depois do novo diagnóstico, ajuste:
    # cfg.stage2.threshold = <p10 novo>

    # # 3) (opção B) Cosine
    # # cfg.stage2.metric = "cosine"
    # # cfg.stage2.threshold = 0.03

    cur = DatasetCurator(cfg)
    dados = cur.curate(dados)  # mesma estrutura de entrada
    relatorio_cur = cur.report

    # relatorio_filtrado = {k: relatorio_cur[k] for k in ["counts", "stage1", "stage2"] if k in relatorio_cur}

    # print(json.dumps(relatorio_filtrado, indent=2, ensure_ascii=False))

    print("🔴 Dados Curados Final: ", len(dados))

    return dados