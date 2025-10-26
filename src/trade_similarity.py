from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union, Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler, StandardScaler


# ==============================================
#  TradeSimilarityIndex
#  - Indexa trades por features numéricas (entrada.*)
#  - Aceita NaN por trade (Ajuste #1)
#  - Mantém mesma lógica central do seu script
#  - Nomeação/API atualizada (Ajuste #10)
#  - Ajuste #2 não é necessário (o trade-alvo não vem no dataset)
# ==============================================


Metric = str  # 'minkowski', 'cosine', 'mahalanobis'
ScalerLike = Union[RobustScaler, StandardScaler]


@dataclass
class TradeSimilarityIndex:
    features: Sequence[str]
    metric: Metric = "minkowski"  # 'minkowski' (p=2 euclid.), 'cosine'
    p: int = 2                    # usado se metric == 'minkowski'
    scaler: Optional[ScalerLike] = None
    imputer_strategy: str = "median"  # 'median' | 'mean' | 'most_frequent' | 'constant'
    fill_value: Optional[float] = None
    nan_threshold: float = 0.95   # remove colunas com >=95% NaN (ajuste leve; igual ao seu)
    feature_weights: Optional[Union[Sequence[float], Dict[str, float]]] = None
    algorithm: str = "auto"       # sklearn NearestNeighbors algorithm
    n_jobs: Optional[int] = None
    verbose: bool = False

    # internos
    imputer_: Optional[SimpleImputer] = field(default=None, init=False)
    scaler_: Optional[ScalerLike] = field(default=None, init=False)
    nn_: Optional[NearestNeighbors] = field(default=None, init=False)
    columns_: List[str] = field(default_factory=list, init=False)
    weights_vec_: Optional[np.ndarray] = field(default=None, init=False)
    X_: Optional[np.ndarray] = field(default=None, init=False)
    meta_: Optional[pd.DataFrame] = field(default=None, init=False)

    def _log(self, *args):
        if self.verbose:
            print(*args)

    @staticmethod
    def _extract_rows_from_trades(trades: Iterable[dict], features: Sequence[str]) -> Tuple[pd.DataFrame, List[dict]]:
        """
        Constrói DataFrame com as features solicitadas. NÃO descarta trades com falta de chave.
        Onde faltar um valor, insere NaN (Ajuste #1). Retorna também a lista de trades originais
        alinhados às linhas do DataFrame.
        """
        rows: List[Dict[str, Any]] = []
        kept_trades: List[dict] = []
        for t in trades:
            entrada = (t.get("entrada") or {})
            row = {f: entrada.get(f, np.nan) for f in features}
            rows.append(row)
            kept_trades.append(t)
        df = pd.DataFrame(rows, columns=list(features))
        return df, kept_trades

    def _make_weights(self, columns: List[str]) -> Optional[np.ndarray]:
        if self.feature_weights is None:
            return None
        if isinstance(self.feature_weights, dict):
            return np.array([float(self.feature_weights.get(c, 1.0)) for c in columns], dtype=float)
        # assume sequência na mesma ordem das columns
        vec = np.asarray(self.feature_weights, dtype=float)
        if vec.shape[0] != len(columns):
            raise ValueError("feature_weights (seq) deve ter o mesmo tamanho de features/columns")
        return vec

    def fit(self, df_or_trades: Union[pd.DataFrame, Iterable[dict]]) -> "TradeSimilarityIndex":
        """Aceita um DataFrame com colunas de features OU uma lista de trades (dicts).
        Se for lista de trades, extrai `features` de `entrada.*` e aceita NaN.
        """
        if isinstance(df_or_trades, pd.DataFrame):
            df = df_or_trades.copy()
            missing_cols = [f for f in self.features if f not in df.columns]
            if missing_cols:
                raise ValueError(f"DataFrame não contém colunas: {missing_cols}")
        else:
            df, trades_list = self._extract_rows_from_trades(df_or_trades, self.features)

        # Remove colunas com NaN excessivo
        frac_nan = df.isna().mean(axis=0)
        kept_cols = [c for c in df.columns if frac_nan[c] < self.nan_threshold]
        if not kept_cols:
            raise ValueError("Todas as features foram descartadas por nan_threshold; reduza o threshold.")
        if len(kept_cols) < len(df.columns):
            self._log("Features removidas por NaN:", [c for c in df.columns if c not in kept_cols])
        df = df[kept_cols]
        self.columns_ = kept_cols

        # Imputer
        self.imputer_ = SimpleImputer(strategy=self.imputer_strategy, fill_value=self.fill_value)
        X = self.imputer_.fit_transform(df.values)

        # Scaler (p/ cosine muitas vezes não é necessário; mantemos comportamento padrão)
        if self.scaler is None:
            self.scaler_ = RobustScaler()
        else:
            self.scaler_ = self.scaler
        X = self.scaler_.fit_transform(X)

        # Pesos
        self.weights_vec_ = self._make_weights(self.columns_)
        if self.weights_vec_ is not None:
            X = X * self.weights_vec_

        # Índice
        # metric_params = {"p": self.p} if self.metric == "minkowski" else None
        # self.nn_ = NearestNeighbors(
        #     metric=self.metric,
        #     metric_params=metric_params,
        #     algorithm=self.algorithm,
        #     n_jobs=self.n_jobs,
        # )
        # Índice (sem passar p no __init__)
        # Índice (sem SyntaxWarning)
        if self.metric == "minkowski":
            # Passe p no __init__ e NÃO em metric_params
            self.nn_ = NearestNeighbors(
                metric="minkowski",
                p=self.p,
                algorithm=self.algorithm,
                n_jobs=self.n_jobs,
            )
        elif self.metric == "mahalanobis":
            # Exemplo: se você usa Mahalanobis, aqui sim usa metric_params
            # (sem incluir 'p', claro)
            VI = np.linalg.pinv(np.cov(self.X_.T))
            self.nn_ = NearestNeighbors(
                metric="mahalanobis",
                metric_params={"VI": VI},
                algorithm=self.algorithm,
                n_jobs=self.n_jobs,
            )
        else:
            # cosine ou outras
            self.nn_ = NearestNeighbors(
                metric=self.metric,
                algorithm=self.algorithm,
                n_jobs=self.n_jobs,
            )
        self.nn_.fit(X)        

        self.X_ = X
        # meta simples (índices, pode-se anexar symbol/timestamp se vierem no DF)
        self.meta_ = pd.DataFrame(index=np.arange(X.shape[0]))
        return self

    def _transform_query(self, query: Union[pd.Series, Dict[str, Any]]) -> np.ndarray:
        if isinstance(query, dict):
            qrow = [query.get(f, np.nan) for f in self.columns_]
        else:
            # Series
            qrow = [query.get(f, np.nan) for f in self.columns_]
        q = np.asarray(qrow, dtype=float).reshape(1, -1)
        q = self.imputer_.transform(q)
        q = self.scaler_.transform(q)
        if self.weights_vec_ is not None:
            q = q * self.weights_vec_
        return q

    def query_k(self, query: Dict[str, Any], k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        if self.nn_ is None:
            raise RuntimeError("Índice não treinado. Chame fit() antes.")
        q = self._transform_query(query)
        dists, idxs = self.nn_.kneighbors(q, n_neighbors=min(k, self.X_.shape[0]))
        return dists[0], idxs[0]

    def query_radius(self, query: Dict[str, Any], radius: float, max_samples: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        if self.nn_ is None:
            raise RuntimeError("Índice não treinado. Chame fit() antes.")
        q = self._transform_query(query)
        idxs = self.nn_.radius_neighbors(q, radius=radius, return_distance=False)[0]
        if len(idxs) == 0:
            return np.array([]), np.array([])
        # calcular distâncias apenas dos selecionados
        subX = self.X_[idxs]
        # brute force local
        d = np.linalg.norm(subX - q, ord=2, axis=1) if self.metric == "minkowski" and self.p == 2 else None
        if d is None:
            # fallback usando kneighbors em lote pequeno
            kn = NearestNeighbors(metric=self.metric, algorithm="brute").fit(subX)
            d, order = kn.kneighbors(q, n_neighbors=len(idxs))
            d = d[0]
            idxs = idxs[order[0]]
        if max_samples is not None and len(idxs) > max_samples:
            order = np.argsort(d)
            idxs = idxs[order][:max_samples]
            d = d[order][:max_samples]
        return d, idxs


# =======================
# Funções utilitárias API (Ajuste #10)
# =======================

def find_similar_trades(
    trades_data: Iterable[dict],
    query_trade: dict,
    features: Sequence[str],
    k: Optional[int] = 10,
    radius: Optional[float] = None,
    metric: Metric = "minkowski",
    p: int = 2,
    scaler: Optional[ScalerLike] = None,
    imputer_strategy: str = "median",
    fill_value: Optional[float] = None,
    nan_threshold: float = 0.95,
    feature_weights: Optional[Union[Sequence[float], Dict[str, float]]] = None,
    algorithm: str = "auto",
    n_jobs: Optional[int] = None,
    return_columns: Optional[Sequence[str]] = None,
    verbose: bool = False,
) -> List[dict]:
    """
    Retorna uma lista de trades "parecidos" ao trade de referência.
    - Aceita NaN por trade (Ajuste #1)
    - Ajuste #2: não aplicamos excluir-self pois o trade de referência NÃO está nos dados
    """
    # monta DF com NaN para ausentes
    df, kept = TradeSimilarityIndex._extract_rows_from_trades(trades_data, features)

    # constrói índice
    index = TradeSimilarityIndex(
        features=features,
        metric=metric,
        p=p,
        scaler=scaler,
        imputer_strategy=imputer_strategy,
        fill_value=fill_value,
        nan_threshold=nan_threshold,
        feature_weights=feature_weights,
        algorithm=algorithm,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    index.fit(df)

    # prepara query a partir de query_trade. Usa os nomes finais (index.columns_)
    q = {f: (query_trade.get("entrada", {}) or {}).get(f, np.nan) for f in index.columns_}

    if radius is not None:
        dists, idxs = index.query_radius(q, radius=radius, max_samples=k)
    else:
        dists, idxs = index.query_k(q, k=k or 10)

    out: List[dict] = []
    for dist, i in zip(dists, idxs):
        t = dict(kept[int(i)])  # cópia rasa
        t["_dist"] = float(dist)
        if return_columns:
            # filtra campos externos para resposta compacta
            filtered = {k: t.get(k) for k in return_columns if k in t}
            filtered["_dist"] = float(dist)
            out.append(filtered)
        else:
            out.append(t)
    return out


def find_similar_trades_batch(
    trades_data: Iterable[dict],
    features: Sequence[str],
    k: Optional[int] = 10,
    radius: Optional[float] = None,
    metric: Metric = "minkowski",
    p: int = 2,
    scaler: Optional[ScalerLike] = None,
    imputer_strategy: str = "median",
    fill_value: Optional[float] = None,
    nan_threshold: float = 0.95,
    feature_weights: Optional[Union[Sequence[float], Dict[str, float]]] = None,
    algorithm: str = "auto",
    n_jobs: Optional[int] = None,
    return_columns: Optional[Sequence[str]] = None,
    verbose: bool = False,
) -> Dict[int, List[dict]]:
    """
    Para cada trade (como se fosse a query), retorna seus vizinhos semelhantes.
    - Usa a mesma indexação única (eficiente) e consulta trade a trade.
    - Aceita NaN por trade (Ajuste #1)
    """
    df, kept = TradeSimilarityIndex._extract_rows_from_trades(trades_data, features)

    index = TradeSimilarityIndex(
        features=features,
        metric=metric,
        p=p,
        scaler=scaler,
        imputer_strategy=imputer_strategy,
        fill_value=fill_value,
        nan_threshold=nan_threshold,
        feature_weights=feature_weights,
        algorithm=algorithm,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    index.fit(df)

    results: Dict[int, List[dict]] = {}
    for row_idx, t in enumerate(kept):
        q = {f: (t.get("entrada", {}) or {}).get(f, np.nan) for f in index.columns_}
        # Não precisamos excluir o próprio trade pois seu uso atual não exige (Ajuste #2)
        if radius is not None:
            dists, idxs = index.query_radius(q, radius=radius, max_samples=k)
        else:
            dists, idxs = index.query_k(q, k=k or 10)
        group: List[dict] = []
        for dist, i in zip(dists, idxs):
            item = dict(kept[int(i)])
            item["_dist"] = float(dist)
            if return_columns:
                filtered = {k: item.get(k) for k in return_columns if k in item}
                filtered["_dist"] = float(dist)
                group.append(filtered)
            else:
                group.append(item)
        results[row_idx] = group

    return results


# =============
# Exemplo de uso
# =============
if __name__ == "__main__":
    # Exemplo mínimo com lista de trades em memória
    trades = [
        {"symbol": "BTCUSDT", "entrada": {"rsi": 20, "adx": 30, "macd": np.nan}},
        {"symbol": "BTCUSDT", "entrada": {"rsi": 22, "adx": np.nan, "macd": 50}},
        {"symbol": "ETHUSDT", "entrada": {"rsi": np.nan, "adx": 31, "macd": 52}},
    ]
    query = {"entrada": {"rsi": 21, "adx": 29, "macd": 51}}

    similar = find_similar_trades(
        trades_data=trades,
        query_trade=query,
        features=["rsi", "adx", "macd"],
        k=2,
        metric="minkowski",
        p=2,
        verbose=True,
    )
    print(similar)
