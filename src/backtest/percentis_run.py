from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import os
import sys
from percentis import calcularPercentis
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from load_data import load_data

def extrair_melhores_por_indicador(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Retorna uma lista de dicts com os melhores cortes por indicador,
    incluindo percentis (inferior/superior), limites (lo/hi) e métricas.
    """
    out = []
    mp = res.get("melhoresPorIndicador", {}) or {}
    for ind, info in mp.items():
        out.append({
            "indicador": ind,
            "tipoFaixa": info.get("tipoFaixa"),
            "percentilInferior": info.get("percentilInferior"),
            "percentilSuperior": info.get("percentilSuperior"),
            "limiteInferior": info.get("limiteInferior"),
            "limiteSuperior": info.get("limiteSuperior"),
            "nTrades": info.get("nTrades"),
            "winrate": (info.get("metricas", {}) or {}).get("winrate"),
            "rentabilidadeMedia": (info.get("metricas", {}) or {}).get("rentabilidadeMedia"),
            "expectancy": (info.get("metricas", {}) or {}).get("expectancy"),
            "profitFactor": (info.get("metricas", {}) or {}).get("profitFactor"),
            "lift_winrate": (info.get("lift", {}) or {}).get("winrate"),
            "lift_rentab": (info.get("lift", {}) or {}).get("rentabilidadeMedia"),
            "lift_expectancy": (info.get("lift", {}) or {}).get("expectancy"),
            "lift_profitFactor": (info.get("lift", {}) or {}).get("profitFactor"),
        })
    # ordena por expectancy desc, PF desc, winrate desc, nTrades desc
    out.sort(key=lambda r: (
        r.get("expectancy") if r.get("expectancy") is not None else -1e18,
        r.get("profitFactor") if r.get("profitFactor") is not None else -1e18,
        r.get("winrate") if r.get("winrate") is not None else -1e18,
        r.get("nTrades") if r.get("nTrades") is not None else -1e18,
    ), reverse=True)
    return out

def melhores_por_indicador_df(res: Dict[str, Any]) -> pd.DataFrame:
    """
    Converte os melhores por indicador em DataFrame.
    """
    rows = extrair_melhores_por_indicador(res)
    if not rows:
        return pd.DataFrame(columns=[
            "indicador","tipoFaixa","percentilInferior","percentilSuperior",
            "limiteInferior","limiteSuperior","nTrades","winrate",
            "rentabilidadeMedia","expectancy","profitFactor",
            "lift_winrate","lift_rentab","lift_expectancy","lift_profitFactor"
        ])
    df = pd.DataFrame(rows)
    # organiza colunas
    cols = ["indicador","tipoFaixa",
            "percentilInferior","percentilSuperior",
            "limiteInferior","limiteSuperior",
            "nTrades","winrate","rentabilidadeMedia","expectancy","profitFactor",
            "lift_winrate","lift_rentab","lift_expectancy","lift_profitFactor"]
    return df[cols]

def todas_faixas_df(res: Dict[str, Any]) -> pd.DataFrame:
    """
    Concatena TODAS as faixas testadas (por indicador) em um único DataFrame.
    Útil para auditoria, plots, etc.
    """
    tudo = res.get("todasAsFaixasTestadas", {}) or {}
    rows = []
    for ind, lst in tudo.items():
        for info in (lst or []):
            metr = info.get("metricas", {}) or {}
            lift = info.get("lift", {}) or {}
            rows.append({
                "indicador": ind,
                "tipoFaixa": info.get("tipoFaixa"),
                "percentilInferior": info.get("percentilInferior"),
                "percentilSuperior": info.get("percentilSuperior"),
                "limiteInferior": info.get("limiteInferior"),
                "limiteSuperior": info.get("limiteSuperior"),
                "nTrades": info.get("nTrades"),
                "winrate": metr.get("winrate"),
                "rentabilidadeMedia": metr.get("rentabilidadeMedia"),
                "expectancy": metr.get("expectancy"),
                "profitFactor": metr.get("profitFactor"),
                "lift_winrate": lift.get("winrate"),
                "lift_rentab": lift.get("rentabilidadeMedia"),
                "lift_expectancy": lift.get("expectancy"),
                "lift_profitFactor": lift.get("profitFactor"),
            })
    if not rows:
        return pd.DataFrame(columns=[
            "indicador","tipoFaixa","percentilInferior","percentilSuperior",
            "limiteInferior","limiteSuperior","nTrades","winrate",
            "rentabilidadeMedia","expectancy","profitFactor",
            "lift_winrate","lift_rentab","lift_expectancy","lift_profitFactor"
        ])
    df = pd.DataFrame(rows)
    # ordena por indicador e, dentro dele, por objective (aprox: expectancy desc, PF desc, etc.)
    df = df.sort_values(
        by=["indicador","expectancy","profitFactor","winrate","nTrades"],
        ascending=[True, False, False, False, False],
        kind="mergesort"  # estável
    ).reset_index(drop=True)
    return df

def pegar_corte_do_indicador(res: Dict[str, Any], indicador: str) -> Optional[Dict[str, Any]]:
    """
    Retorna o dict do 'melhor corte' para um indicador específico (ou None).
    """
    return (res.get("melhoresPorIndicador", {}) or {}).get(indicador)

def percentis_do_indicador(res: Dict[str, Any], indicador: str) -> Optional[Dict[str, Any]]:
    """
    Retorna um dicionário só com os percentis/limites do 'melhor por indicador'.
    Útil quando você só quer aplicar o filtro depois.
    """
    info = pegar_corte_do_indicador(res, indicador)
    if not info:
        return None
    return {
        "indicador": indicador,
        "tipoFaixa": info.get("tipoFaixa"),
        "percentilInferior": info.get("percentilInferior"),
        "percentilSuperior": info.get("percentilSuperior"),
        "limiteInferior": info.get("limiteInferior"),
        "limiteSuperior": info.get("limiteSuperior"),
        "nTrades": info.get("nTrades"),
    }

def resumo_baseline(res: Dict[str, Any]) -> Dict[str, Any]:
    """
    Retorna só o baseline (métricas do universo) para você comparar rápido.
    """
    return res.get("resumoBaseline", {}) or {}

def extrair_cortes_dict(res: dict, indicadores_cfg: list[dict]) -> dict:
    """
    Gera dicionário simples com min/max respeitando a config inicial dos indicadores.

    Exemplo de saída:
    {
        "adx": {"min": 22},
        "rsi3c": {"min": 18.35},
        "roc": {"max": 1.2},
    }
    """
    # indexa configs por nome
    cfg_map = {}
    for cfg in indicadores_cfg:
        nome = cfg.get("nome")
        if nome:
            cfg_map[nome] = {"min": cfg.get("min", False), "max": cfg.get("max", False)}

    saida = {}
    mp = res.get("melhoresPorIndicador", {}) or {}

    for ind, info in mp.items():
        tipo = info.get("tipoFaixa")
        d = {}

        # pega config declarada
        cfg = cfg_map.get(ind, {"min": True, "max": True})
        usar_min, usar_max = cfg["min"], cfg["max"]

        if tipo == "min" and usar_min:
            val = info.get("limiteInferior") or info.get("limiteSuperior")
            if val is not None:
                d["min"] = float(val)

        elif tipo == "max" and usar_max:
            val = info.get("limiteSuperior") or info.get("limiteInferior")
            if val is not None:
                d["max"] = float(val)

        elif tipo == "range":
            lo = info.get("limiteInferior")
            hi = info.get("limiteSuperior")
            if usar_min and lo is not None:
                d["min"] = float(lo)
            if usar_max and hi is not None:
                d["max"] = float(hi)

        if d:  # só adiciona se tiver algo
            saida[ind] = d

    return saida

def validar_faixa_minima(res: dict, indicador: str, min_local: int = 50) -> bool:
    """
    Verifica se o indicador tem uma faixa válida no resultado
    e se o número de trades dessa faixa é >= min_local.
    """
    mp = res.get("melhoresPorIndicador", {}) or {}
    info = mp.get(indicador)
    if not info:
        return False
    return info.get("nTrades", 0) >= min_local  


if __name__ == "__main__":
    dados_json_treino, dados_json_teste = load_data(1719878400000, 1722556800000, 1719878400000, 1722556800000, "trades0.json")

    trades_filtrados = []

    indicadores = [
        {"nome": "rsi3c", "min": True},   # , "max": True # testa min, max e (por padrão) ranges também
        {"nome": "adx", "min": True},
        {"nome": "roc", "min": True},
        {"nome": "vwap3c", "min": True},
    ]

    op = {
        "vencedorPor": "lucro",
        "percentis": [5,10,25,50,75,90,95],  # pode omitir (default)
        "buscaDinamica": True,
        "objetivo": "expectancy",
        "minTradesFaixa": 200,
        "removerOutliers": True,
        "ordem": "recent-first",  # respeita recência dentro do escopo recebido
        "testarRanges": True,
        # "exigirLiftMinimo": True, "liftMinimo": 0.02,  # ligue quando quiser forçar ganhos mínimos
    }

    res = calcularPercentis(dados_json_treino, indicadores, op)

    # print(res["melhoresPorIndicador"])

    # (Opcional) combinação gulosa de 2 indicadores
    # combo = combinar_guloso_2indicadores(res)  # retorna a sequência e as faixas escolhidas
    # ---------- Exemplo de uso ----------
    # res = calcularPercentis(trades_filtrados, indicadores, op)
    df_best = melhores_por_indicador_df(res)
    df_all  = todas_faixas_df(res)
    print(df_best)
    print(resumo_baseline(res))
    # print(percentis_do_indicador(res, "rsi"))
    cortes = extrair_cortes_dict(res, indicadores)
    print(cortes)
    # saída possível:
    # {
    #   "adx": {"min": 22.0},
    #   "rsi3c": {"min": 18.35, "max": 70.5},
    #   "roc": {"min": 0.0},
    #   "vwap3c": {"min": 0.0}
    # }

    # verificar se a faixa do rsi3c é válida
    # if validar_faixa_minima(res, "rsi3c", 50):
    #     print("Posso confiar na faixa do rsi3c")
    # else:
    #     print("Amostra insuficiente, melhor não usar")