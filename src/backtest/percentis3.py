from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Iterable
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
# =========================
# Utilitários
# =========================

def _winsorize_series(s: pd.Series, lower_q=0.01, upper_q=0.99):
    lo, hi = s.quantile([lower_q, upper_q]).values
    return s.clip(lo, hi)

@dataclass
class IndicadorCfg:
    nome: str
    min: bool = False    # testar cortes ">= percentil"
    max: bool = False    # testar cortes "<= percentil"
    # opcional dirigido (se quiser usar)
    alvo: Optional[float] = None
    lado: Optional[str] = None  # "acima"|"abaixo"

@dataclass
class Opcoes:
    vencedorPor: str = "lucro"  # "lucro" | "variacao"
    percentis: Optional[List[int]] = None  # default definido abaixo
    buscaDinamica: bool = True
    objetivo: str = "expectancy"  # "expectancy"|"profit_factor"|"rentabilidade"|"winrate"
    minTradesFaixa: int = 200
    removerOutliers: bool = True
    filtroSimbolos: Optional[List[str]] = None

    # ordem/recência dentro do escopo recebido
    preferirRecencia: bool = True
    ordem: str = "recent-first"  # "recent-first" | "old-first"
    estavel: bool = True

     # NOVO: limite de winners usados para calcular percentis
    maxWinnersAnalise: Optional[int] = None

    # dinâmica / grade
    passoPercentil: int = 5           # para grid dinâmica (5 => 5,10,15,...,95)
    percentisFixos: Optional[List[int]] = None  # se quiser diferenciar dos "percentis" principais
    testarRanges: bool = True
    maxRangesPorIndicador: int = 80

    # penalização/robustez simples
    liftMinimo: float = 0.02  # em expectancy
    exigirLiftMinimo: bool = False  # deixe False no início; ative depois se quiser “forçar” ganho mínimo

    # coluna de “rentabilidade média” para report
    usarRentabilidadeEm: str = "porcentagemVariacao"  # ou "lucro"

    autoSelect: bool = True         # ativa seleção automática
    topK: int = 1                   # quantos indicadores pegar
    minSamplesFeature: float = 0.6  # % mínima de valores não-NaN por featurei
    minCorrAbs: float = 0.03        # se |corr| < isso, tentamos "range"
    timeAwareCV: bool = True        # validação temporal p/ importância
    weightRecency: Optional[float] = None  # λ para decaimento temporal (opcional)

    # como tratar faixas vindas do res ao APLICAR os cortes:
    # "respect" = usa tipoFaixa do res (min/max/range)
    # "minmax_only" = força range -> min/max conforme cfg/auto
    # "whitelist_range" = só permite range nos indicadores listados
    forceFaixaPolicy: str = "minmax_only"
    rangeWhitelist: set = field(default_factory=set)  # ex.: {"pb","bandwidth"}

DEFAULT_PERCENTIS = [5, 10, 25, 50, 75, 90, 95]

# =========================
# Métricas
# =========================

def _calc_metrics(df: pd.DataFrame, vencedorPor: str, usarRentabilidadeEm: str) -> Dict[str, float]:
    if df.empty:
        return dict(winrate=np.nan, rentabilidadeMedia=np.nan, expectancy=np.nan, profitFactor=np.nan)

    # vencedor
    if vencedorPor == "lucro":
        wins_mask = df["lucro"] > 0
        gains = df.loc[wins_mask, "lucro"].astype(float)
        losses = df.loc[~wins_mask, "lucro"].astype(float)
    else:  # "variacao"
        wins_mask = df["porcentagemVariacao"] > 0
        gains = df.loc[wins_mask, "porcentagemVariacao"].astype(float)
        losses = df.loc[~wins_mask, "porcentagemVariacao"].astype(float)

    n = len(df)
    wins = wins_mask.sum()
    winrate = wins / n if n else np.nan

    # rentabilidade média reportada
    rent_col = usarRentabilidadeEm if usarRentabilidadeEm in df.columns else "porcentagemVariacao"
    rentabilidadeMedia = df[rent_col].astype(float).mean() if not df.empty else np.nan

    # expectancy
    avg_gain = gains.mean() if len(gains) else 0.0
    avg_loss_abs = (-losses[losses < 0]).mean() if (len(losses) and (losses < 0).any()) else 0.0
    expectancy = (winrate * avg_gain) - ((1 - winrate) * avg_loss_abs) if not np.isnan(winrate) else np.nan

    # profit factor
    sum_gains_abs = gains[gains > 0].sum() if len(gains) else 0.0
    sum_losses_abs = (-losses[losses < 0]).sum() if len(losses) else 0.0
    profit_factor = (sum_gains_abs / sum_losses_abs) if sum_losses_abs > 0 else np.inf

    return dict(
        winrate=float(winrate),
        rentabilidadeMedia=float(rentabilidadeMedia),
        expectancy=float(expectancy),
        profitFactor=float(profit_factor),
    )

def _lift(a: Dict[str, float], b: Dict[str, float]) -> Dict[str, float]:
    # retorna a - b para cada métrica (ganho absoluto)
    return {
        "winrate": (a["winrate"] - b["winrate"]) if (not np.isnan(a["winrate"]) and not np.isnan(b["winrate"])) else np.nan,
        "rentabilidadeMedia": (a["rentabilidadeMedia"] - b["rentabilidadeMedia"]) if (not np.isnan(a["rentabilidadeMedia"]) and not np.isnan(b["rentabilidadeMedia"])) else np.nan,
        "expectancy": (a["expectancy"] - b["expectancy"]) if (not np.isnan(a["expectancy"]) and not np.isnan(b["expectancy"])) else np.nan,
        "profitFactor": (a["profitFactor"] - b["profitFactor"]) if (np.isfinite(a["profitFactor"]) and np.isfinite(b["profitFactor"])) else (np.inf if np.isfinite(a["profitFactor"]) and not np.isfinite(b["profitFactor"]) else np.nan),
    }

# =========================
# SAnitizacão segura de dados
# =========================

def _safe_perm_importance(est, X_test, y_test, scoring="roc_auc", n_repeats=5):
    # Sanitiza o slice de teste
    X_test = X_test.astype("float64").replace([np.inf, -np.inf], np.nan)
    # preenche NaN com mediana da própria amostra de teste (ou troque para mediana do train se preferir)
    X_test = X_test.fillna(X_test.median(numeric_only=True))
    try:
        r = permutation_importance(
            est, X_test, y_test,
            n_repeats=n_repeats, random_state=42, n_jobs=1, scoring=scoring
        )
        return pd.Series(r.importances_mean, index=X_test.columns)
    except Exception:
        # fallback mais estável caso o ROC_AUC falhe (ex.: classe única)
        r = permutation_importance(
            est, X_test, y_test,
            n_repeats=n_repeats, random_state=42, n_jobs=1, scoring="accuracy"
        )
        return pd.Series(r.importances_mean, index=X_test.columns)

# =========================
# Auto-seleção de indicadores
# =========================

def get_entrada_keys(trades) -> set:
    """
    Retorna o conjunto de chaves que aparecem em trade['entrada'] ao longo da lista.
    Aceita list[dict] ou DataFrame flatten (ignora DataFrame).
    """
    keys = set()
    if isinstance(trades, list):
        for t in trades:
            ent = (t.get("entrada") or {})
            keys.update(ent.keys())
    return keys

def auto_select_indicadores(
    df, vencedorPor="lucro", topK=8,
    minSamplesFeature=0.6, minCorrAbs=0.03,
    timeAwareCV=True, weightRecency=None,
    trades_raw=None, usar_somente_entrada=True, allowed_cols=None
):
    """
    - trades_raw: passe a lista original (list[dict]) usada para montar df.
    - usar_somente_entrada=True: limita a features vindas de trades.entrada
    - allowed_cols: opcional, override explícito de quais colunas considerar (lista/ set)
    """
    # 1) target (igual antes)
    y = (df["lucro"] > 0).astype(int) if vencedorPor=="lucro" else (df["porcentagemVariacao"] > 0).astype(int)

    # 2) definir universo de colunas permitidas
    permitidas = None
    if allowed_cols:
        permitidas = set(allowed_cols)
    elif usar_somente_entrada and trades_raw is not None and isinstance(trades_raw, list):
        permitidas = get_entrada_keys(trades_raw)       # <- SOMENTE chaves de 'entrada'
    # se df já veio flatten e você não tem trades_raw, pode passar allowed_cols manualmente

    # 3) montar X somente com colunas permitidas (e numéricas)
    ban = {"lucro","porcentagemVariacao","tipo","precoCompra","precoVenda","valorInvestido",
           "data","saldoApos","symbol","saida","entrada","timestamp","preco_compra","preco_venda"}
    Xnum = df.select_dtypes(include=["number"]).copy()
    cols = [c for c in Xnum.columns if c not in ban and (permitidas is None or c in permitidas)]
    X = Xnum[cols]
    # ---- resto da função igual (filtros NaN/variância, imputação, padronização, L1+permutation, direção min/max/range) ----

    # 4) imputação simples + padronização
    med = X.median(numeric_only=True)
    X = X.fillna(med)
    mu = X.mean(); sd = X.std().replace(0, 1.0)
    Z = (X - mu) / sd

    
    # sanitiza colunas
    # ----------------------------------------------------------------
    # 0) garantir float64
    # Garantir estabilidade numérica global
    Z = Z.astype("float64").replace([np.inf, -np.inf], np.nan)
    # tira colunas com muita ausência / variância ~0 (se ainda existirem)
    var0 = [c for c in Z.columns if np.isclose(Z[c].var(ddof=0), 0.0)]
    if var0:
        Z = Z.drop(columns=var0)
    # preenche NaN remanescentes com mediana e aplica um clip de segurança
    Z = Z.fillna(Z.median(numeric_only=True)).clip(-8.0, 8.0)

    

    # ---------------------------------------------------------------

    # 5) pesos de recência (opcional)
    sample_weight = None
    if weightRecency:
        # supõe coluna 'timestamp' (ms) já achatada no df — senão, pode pular
        if "timestamp" in df.columns:
            t = (df["timestamp"] - df["timestamp"].min()) / (df["timestamp"].max() - df["timestamp"].min() + 1e-9)
            sample_weight = np.exp(weightRecency * t)  # crescente com recência
        else:
            sample_weight = None
    
    # 6) importância: L1-logistic + AUC univariado (robusto)
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000)
    clf.fit(Z, y, sample_weight=sample_weight)
    coef_abs = pd.Series(np.abs(clf.coef_[0]), index=Z.columns)

    # --- AQUI ENTRA O AUC UNIVARIADO em vez de permutation_importance ---
    def _auc_univariado(Zdf: pd.DataFrame, yvec) -> pd.Series:
        y_arr = np.asarray(yvec)
        # se o y de avaliação tiver 1 classe só, retorna 0.5 pra tudo
        if len(np.unique(y_arr)) < 2:
            return pd.Series(0.5, index=Zdf.columns)
        vals = {}
        for c in Zdf.columns:
            s = Zdf[c].values
            if not np.isfinite(s).all() or np.std(s) == 0:
                vals[c] = 0.5
                continue
            try:
                auc = roc_auc_score(y_arr, s)
                auc = max(auc, 1.0 - auc)   # simetriza (>= 0.5)
                if not np.isfinite(auc):
                    auc = 0.5
            except Exception:
                auc = 0.5
            vals[c] = float(auc)
        return pd.Series(vals, index=Zdf.columns)

    # Nota: podemos usar exatamente o mesmo Z (já sanitizado e clipado)
    perm_scores = _auc_univariado(Z, y)
    # --- FIM do AUC univariado ---
    
    # score combinado
    imp = (coef_abs.rank(pct=True) + perm_scores.rank(pct=True)) / 2.0
    selecionados = list(imp.sort_values(ascending=False).head(topK).index)
    
    # 7) direção min/max (robusto; range desativado por enquanto)
    direcao = {}
    for col in selecionados:
        s = Z[col]  # já padronizado (z-score), sem NaN/Inf e clipado
        # bins em quantis para comparar topo vs fundo
        try:
            qs = np.quantile(s, [0.2, 0.4, 0.6, 0.8])
        except Exception:
            # fallback simples caso algo dê errado nos quantis
            qs = np.array([-0.842, -0.253, 0.253, 0.842])  # ~quintis em normal padrão

        bins = np.digitize(s, qs, right=True)  # 0..4
        win_by_bin = pd.Series(y).groupby(bins).mean()

        top = float(win_by_bin.get(4, np.nan))
        bot = float(win_by_bin.get(0, np.nan))

        if np.isfinite(top) and np.isfinite(bot):
            # topo melhor que fundo -> maior é melhor -> "min"
            # fundo melhor que topo -> menor é melhor -> "max"
            direcao[col] = "min" if (top >= bot) else "max"
        else:
            # fallback: usa correlação se os bins ficaram degenerados
            with np.errstate(all='ignore'):
                corr = np.corrcoef(s, y)[0, 1]
            if not np.isfinite(corr):
                corr = 0.0
            direcao[col] = "min" if corr >= 0 else "max"
    
    return selecionados, direcao

# =========================
# Núcleo
# =========================

def calcularPercentis(
    trades: List[Dict[str, Any]],
    indicadores: List[Dict[str, Any] | IndicadorCfg],
    opcoes: Optional[Dict[str, Any] | Opcoes] = None,
) -> Dict[str, Any]:
    """
    Calcula faixas por percentis (obtidos nos vencedores) e avalia o efeito (winrate, rentabilidade média, expectancy, profit factor)
    ao aplicar as faixas no universo do escopo (wins+losses). Seleciona a melhor faixa por indicador.

    Parameters
    ----------
    trades : list of dict
        Lista de trades (escopo já filtrado temporalmente por função externa).
    indicadores : list
        Cada item pode ser {"nome":"rsi", "min":true, "max":true} etc.
    opcoes : dict|Opcoes
        Ver @dataclass Opcoes para parâmetros.

    Returns
    -------
    dict:
        {
          "resumoBaseline": {...},
          "melhoresPorIndicador": { indicador: faixa_dict, ... },
          "todasAsFaixasTestadas": { indicador: [faixa_dict, ...] },
          "parametros": {...}
        }
    """
    # ------ preparar opções
    if isinstance(opcoes, dict) or opcoes is None:
        _o = Opcoes(**(opcoes or {}))
    else:
        _o = opcoes

    percentis_fixos = _o.percentis or DEFAULT_PERCENTIS
    percentis_grid = _o.percentisFixos or percentis_fixos  # permite diferenciar se quiser


    # ------ carregar em DataFrame
    if not trades:
        return {
            "resumoBaseline": {},
            "melhoresPorIndicador": {},
            "todasAsFaixasTestadas": {},
            "parametros": _o.__dict__,
        }

    # flaten entrada.* em colunas
    rows = []
    for t in trades:
        base = {k: v for k, v in t.items() if k != "entrada"}
        entrada = t.get("entrada", {}) or {}
        # prefixo "entrada." é desnecessário; traga direto, evitando conflitos:
        merged = {**base, **entrada}
        rows.append(merged)

    df = pd.DataFrame(rows)

    # garantir colunas essenciais
    for col in ["lucro", "porcentagemVariacao", "entrada.timestamp"]:
        if col not in df.columns:
            # "entrada.timestamp" virou "timestamp" no flatten acima
            pass
    # tentar localizar timestamp
    ts_col = "timestamp" if "timestamp" in df.columns else ("entrada.timestamp" if "entrada.timestamp" in df.columns else None)

    # ------ ordenar estável por timestamp (default: recentes primeiro)
    if ts_col is not None:
        # sort_estável: ties preservam ordem original
        ascending = (_o.ordem == "old-first")
        df = df.sort_values(by=[ts_col], ascending=ascending, kind="mergesort").reset_index(drop=True)

    # ------ filtro por símbolo (se houver)
    if _o.filtroSimbolos:
        if "symbol" in df.columns:
            df = df[df["symbol"].isin(_o.filtroSimbolos)].reset_index(drop=True)

    if df.empty:
        return {
            "resumoBaseline": {},
            "melhoresPorIndicador": {},
            "todasAsFaixasTestadas": {},
            "parametros": _o.__dict__,
        }
    
    # ------ auto-seleciona indicadores (opcional)
    if _o.autoSelect and (indicadores is None or len(indicadores) == 0):
        # 1) auto-seleciona indicadores + direção
        selecionados, direcao = auto_select_indicadores(df, vencedorPor=_o.vencedorPor,
                                                        topK=_o.topK,
                                                        minSamplesFeature=_o.minSamplesFeature,
                                                        minCorrAbs=_o.minCorrAbs,
                                                        timeAwareCV=_o.timeAwareCV,
                                                        weightRecency=_o.weightRecency)
        # 2) converte para o formato que sua função já espera
        indicadores = []
        for nome in selecionados:
            d = direcao.get(nome, "min")  # fallback
            indicadores.append({
                "nome": nome,
                "min":  d in ("min","range"),
                "max":  d in ("max","range"),
            })

        # (opcional) logar a decisão
        meta_auto = {"selecionados": selecionados, "direcao": direcao}
    else:
        meta_auto = None   
    
    # ------ winsorização (opcional) em colunas de resultado
    if _o.removerOutliers:
        for col in ["lucro", "porcentagemVariacao"]:
            if col in df.columns:
                df[col] = _winsorize_series(df[col].astype(float), 0.01, 0.99)

    # ------ baseline (no escopo recebido)
    baseline = _calc_metrics(df, _o.vencedorPor, _o.usarRentabilidadeEm)
    baseline_n = len(df)

    # ------ preparar configs de indicadores
    cfgs: List[IndicadorCfg] = []
    for it in indicadores:
        if isinstance(it, IndicadorCfg):
            cfgs.append(it)
        else:
            nome = it.get("nome") or it.get("indicator") or it.get("id")
            cfgs.append(
                IndicadorCfg(
                    nome=nome,
                    min=bool(it.get("min", False)),
                    max=bool(it.get("max", False)),
                    alvo=it.get("alvo"),
                    lado=it.get("lado"),
                )
            )

    melhores_por_indicador: Dict[str, Dict[str, Any]] = {}
    todas_faixas: Dict[str, List[Dict[str, Any]]] = {}

    # ------ máscara de vencedores (para gerar os percentis)
    if _o.vencedorPor == "lucro":
        mask_vencedor = df["lucro"] > 0
    else:
        mask_vencedor = df["porcentagemVariacao"] > 0

    df_wins = df[mask_vencedor]

    # limitar número de winners usados para calcular percentis (se configurado)
    if _o.maxWinnersAnalise and len(df_wins) > _o.maxWinnersAnalise:
        # pega os mais recentes (porque df já foi ordenado por timestamp antes)
        df_wins = df_wins.tail(_o.maxWinnersAnalise)

    # ------ função para ranquear faixas pelo objetivo
    def _chave_objetivo(metr: Dict[str, float]) -> Tuple:
        # ordenar por objetivo DESC, depois PF DESC, winrate DESC, n DESC
        obj = _o.objetivo
        prim = metr.get(obj, -np.inf if obj != "profit_factor" else -np.inf)
        return (
            # cuidado com inf/NaN: transforme para números comparáveis
            (prim if np.isfinite(prim) else (-1e18 if obj != "profit_factor" else 1e18)),
            (metr.get("profitFactor", -1e18) if np.isfinite(metr.get("profitFactor", np.nan)) else -1e18),
            (metr.get("winrate", -1e18)),
            (metr.get("_n", -1e18)),
        )

    # ------ loop por indicador
    for cfg in cfgs:
        ind = cfg.nome
        if ind not in df.columns:
            # indicador ausente nesse escopo: pule
            continue

        # valores válidos nos vencedores para construir percentis
        s_w = df_wins[ind].astype(float)
        s_w = s_w[~s_w.isna()]
        if s_w.empty:
            continue

        # grade de percentis
        P_fixed = np.array(percentis_fixos, dtype=float)
        if _o.buscaDinamica:
            grid = list(range(5, 100, _o.passoPercentil))  # 5..95
            P_grid = np.array(grid, dtype=float)
        else:
            P_grid = P_fixed

        # pré-calcular quantis
        qs = np.percentile(s_w.values, P_grid) if len(s_w) else np.array([])
        qmap = dict(zip(P_grid, qs))

        # candidatos de faixas
        candidatos: List[Tuple[str, Dict[str, float]]] = []

        # cortes simples (min/max)
        if cfg.min or (not cfg.min and not cfg.max and not _o.testarRanges):
            for p in P_grid:
                candidatos.append(("min", {"p": p, "lim": qmap[p]}))
        if cfg.max or (not cfg.min and not cfg.max and not _o.testarRanges):
            for p in P_grid:
                candidatos.append(("max", {"p": p, "lim": qmap[p]}))

        # ranges P_i..P_j
        if _o.testarRanges:
            # use uma grade mais rala para ranges para não explodir
            rg = list(range(5, 100, max(_o.passoPercentil, 10)))  # ex.: 5,15,25,...95
            qs_r = np.percentile(s_w.values, rg) if len(s_w) else np.array([])
            qmap_r = dict(zip(rg, qs_r))
            pares = []
            for i, pi in enumerate(rg):
                for pj in rg[i+1:]:
                    pares.append((pi, pj))
            # limitar total de ranges testados
            if len(pares) > _o.maxRangesPorIndicador:
                # amostragem uniforme
                idx = np.linspace(0, len(pares)-1, _o.maxRangesPorIndicador, dtype=int)
                pares = [pares[k] for k in idx]
            for pi, pj in pares:
                candidatos.append(("range", {"pi": pi, "pj": pj, "lo": qmap_r[pi], "hi": qmap_r[pj]}))

        # aplicação de cada faixa no universo e avaliação
        resultados: List[Dict[str, Any]] = []
        for tipo, params in candidatos:
            if tipo == "min":
                mask = df[ind].astype(float) >= params["lim"]
                p_inf = params["p"]; p_sup = None
                lo, hi = params["lim"], None
            elif tipo == "max":
                mask = df[ind].astype(float) <= params["lim"]
                p_inf = None; p_sup = params["p"]
                lo, hi = None, params["lim"]
            else:  # "range"
                lo, hi = params["lo"], params["hi"]
                mask = (df[ind].astype(float) >= lo) & (df[ind].astype(float) <= hi)
                p_inf, p_sup = params["pi"], params["pj"]

            sub = df[mask]
            n = len(sub)
            
            if n < _o.minTradesFaixa:
                continue

            metr = _calc_metrics(sub, _o.vencedorPor, _o.usarRentabilidadeEm)
            metr["_n"] = n
            lift = _lift(metr, baseline)

            # se quiser exigir lift mínimo em expectancy
            if _o.exigirLiftMinimo and not np.isnan(lift["expectancy"]):
                if (lift["expectancy"] < _o.liftMinimo):
                    continue

            resultados.append({
                "indicador": ind,
                "tipoFaixa": tipo,
                "limiteInferior": lo,
                "limiteSuperior": hi,
                "percentilInferior": p_inf,
                "percentilSuperior": p_sup,
                "nTrades": n,
                "metricas": {k: float(v) for k, v in metr.items() if k != "_n"},
                "baseline": {**baseline, "nTrades": baseline_n},
                "lift": {k: (float(v) if np.isfinite(v) else (float("inf") if v == np.inf else np.nan)) for k, v in lift.items()},
            })

        if not resultados:
            continue

        # escolher a melhor por indicador
        # ordene pelos critérios do objetivo
        resultados_sorted = sorted(resultados, key=lambda x: _chave_objetivo({**x["metricas"], "_n": x["nTrades"]}), reverse=True)
        melhores_por_indicador[ind] = resultados_sorted[0]
        todas_faixas[ind] = resultados_sorted

    return {
        "resumoBaseline": {**baseline, "nTrades": baseline_n},
        "melhoresPorIndicador": melhores_por_indicador,
        "todasAsFaixasTestadas": todas_faixas,
        "autoSelectInfo": meta_auto,
        "parametros": {
            **_o.__dict__,
            "nWinnersDisponiveis": int(mask_vencedor.sum()),
            "nWinnersUsados": int(len(df_wins)),
        },
    }

# =========================
# Fase 2 (opcional): combinação gulosa de 2 indicadores
# =========================

def combinar_guloso_2indicadores(resultado_percentis: Dict[str, Any], indicadores_ordem: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Recebe a saída de calcularPercentis(...) e seleciona, de forma gulosa,
    a melhor faixa do 1º indicador e, em seguida, a melhor faixa do 2º indicador
    (apenas a “melhor por indicador” já calculada).

    indicators_ordem: se None, usa a ordenação natural pela métrica-alvo implícita:
      - ordena "melhoresPorIndicador" por expectancy desc, PF desc, winrate desc, n desc.

    Retorna um dicionário com a sequência escolhida e as faixas.
    (Obs: aqui não re-filtramos o DataFrame original; a aplicação combinada deve ser feita
    fora, usando as condições de ambas as faixas. Este helper apenas escolhe as faixas.)
    """
    mp = resultado_percentis.get("melhoresPorIndicador", {})
    if not mp:
        return {"sequencia": [], "faixas": []}

    itens = []
    for k, v in mp.items():
        metr = v.get("metricas", {})
        n = v.get("nTrades", 0)
        key = (
            metr.get("expectancy", -1e18),
            (metr.get("profitFactor", -1e18) if np.isfinite(metr.get("profitFactor", np.nan)) else -1e18),
            metr.get("winrate", -1e18),
            n
        )
        itens.append((k, key, v))
    itens_sorted = sorted(itens, key=lambda x: x[1], reverse=True)

    if indicadores_ordem:
        # respeitar ordem fornecida, mas mantendo apenas os que existem
        nomes = [i for i in indicadores_ordem if i in mp]
    else:
        nomes = [k for k, _, _ in itens_sorted]

    # pega no máximo 2
    nomes = nomes[:2]
    faixas = [mp[n] for n in nomes]
    return {"sequencia": nomes, "faixas": faixas}


# if __name__ == "__main__":