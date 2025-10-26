import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.impute import SimpleImputer
import json
from typing import List, Dict, Any, Optional
from load_data import load_data, name_json

class SimilarTrades:
    def __init__(self, features, scaler="robust", metric="minkowski", p=2, feature_weights=None, 
                 nan_threshold=0.5, impute_strategy="median"):
        """
        features: lista de colunas (ex: ['rsi','adx','macd', ...])
        scaler: 'standard' (z-score) ou 'robust' (mediana/IQR, bom com outliers)
        metric: 'minkowski' (p=2 = euclidiana), 'cosine', 'mahalanobis' (exige cov)
        p: parâmetro da Minkowski (2 = euclidiana; 1 = Manhattan)
        feature_weights: array/list do mesmo tamanho de features para ponderar a distância
        nan_threshold: proporção máxima de NaN permitida por feature (0.5 = 50%)
        impute_strategy: 'median', 'mean', 'constant' para imputação de valores NaN
        """
        self.features = features
        self.metric = metric
        self.p = p
        self.scaler = RobustScaler() if scaler=="robust" else StandardScaler()
        self.nn = None
        self.VI = None  # para mahalanobis
        self.feature_weights = np.array(feature_weights) if feature_weights is not None else None
        self.nan_threshold = nan_threshold
        self.impute_strategy = impute_strategy
        self.imputer = None
        self.valid_features = None

    def _clean_features(self, df):
        """
        Remove features com muitos valores NaN e prepara imputação para os demais
        """
        # Verificar quais features têm muitos valores NaN
        nan_counts = df[self.features].isnull().sum()
        nan_proportions = nan_counts / len(df)
        
        # Manter apenas features com proporção de NaN abaixo do threshold
        self.valid_features = [f for f in self.features if nan_proportions[f] <= self.nan_threshold]
        
        if not self.valid_features:
            raise ValueError(f"Nenhuma feature válida encontrada. Todas têm mais de {self.nan_threshold*100}% de valores NaN")
        
        # print(f"Features válidas: {self.valid_features}")
        # print(f"Features removidas: {[f for f in self.features if f not in self.valid_features]}")
        
        # Criar imputer para os valores NaN restantes
        self.imputer = SimpleImputer(strategy=self.impute_strategy)
        
        return df[self.valid_features]

    def _transform(self, X):
        # Garantir que X seja um DataFrame sem nomes de colunas para evitar warnings
        if hasattr(X, 'columns'):
            X_values = X[self.valid_features].values
        else:
            X_values = X
        
        # Verificar e tratar NaN na query
        if np.isnan(X_values).any():
            print("Aviso: NaN encontrado na query. Aplicando imputação...")
            X_values = self.imputer.transform(X_values.reshape(1, -1))
        
        Z = self.scaler.transform(X_values)
        if self.feature_weights is not None:
            # Ajustar pesos para apenas as features válidas
            valid_weights = [self.feature_weights[self.features.index(f)] for f in self.valid_features]
            Z = Z * np.array(valid_weights)
        return Z

    def fit(self, df):
        self.df = df.reset_index(drop=True).copy()
        
        # Limpar features e aplicar imputação
        df_clean = self._clean_features(self.df)
        X = self.imputer.fit_transform(df_clean)
        
        # Verificar se ainda há NaN após imputação
        if np.isnan(X).any():
            print("Aviso: Ainda há valores NaN após imputação. Removendo linhas com NaN...")
            mask = ~np.isnan(X).any(axis=1)
            X = X[mask]
            self.df = self.df[mask].reset_index(drop=True)
        
        # Atualizar DataFrame com valores imputados
        self.df[self.valid_features] = X
        
        Xs = self.scaler.fit_transform(X)

        if self.feature_weights is not None:
            # Ajustar pesos para apenas as features válidas
            valid_weights = [self.feature_weights[self.features.index(f)] for f in self.valid_features]
            Xs = Xs * np.array(valid_weights)

        metric_params = None
        if self.metric == "mahalanobis":
            # VI = inversa da covariância em espaço já escalado/ponderado
            cov = np.cov(Xs, rowvar=False) + 1e-9*np.eye(Xs.shape[1])
            self.VI = np.linalg.inv(cov)
            metric_params = {"VI": self.VI}

        self.nn = NearestNeighbors(metric=self.metric, p=self.p if self.metric=="minkowski" else None,
                                   metric_params=metric_params, n_neighbors=1)
        self.nn.fit(Xs)
        return self

    def query_k(self, query_dict, k=50, return_columns=None):
        # Usar apenas features válidas na query
        valid_query = {f: query_dict[f] for f in self.valid_features if f in query_dict}
        
        # Verificar se todas as features válidas estão presentes
        missing_features = [f for f in self.valid_features if f not in valid_query]
        if missing_features:
            raise ValueError(f"Features ausentes na query: {missing_features}")
        
        q = np.array([[valid_query[f] for f in self.valid_features]], dtype=float)
        qz = self._transform(pd.DataFrame(q, columns=self.valid_features))
        dists, idx = self.nn.kneighbors(qz, n_neighbors=min(k, len(self.df)))
        res = self.df.iloc[idx[0]].copy()
        res["_dist"] = dists[0]
        return res if return_columns is None else res[return_columns + ["_dist"]]

    def query_radius(self, query_dict, radius=1.0, max_samples=1000, return_columns=None):
        """
        radius está no espaço escalado (z-score ou robust). Regra prática:
        - 0.5 ~ bem próximo; 1.0 ~ próximo; 2.0 ~ mais amplo.
        max_samples: None para retornar todos, ou número máximo de amostras
        """
        # Usar apenas features válidas na query
        valid_query = {f: query_dict[f] for f in self.valid_features if f in query_dict}
        
        # Verificar se todas as features válidas estão presentes
        missing_features = [f for f in self.valid_features if f not in valid_query]
        if missing_features:
            raise ValueError(f"Features ausentes na query: {missing_features}")
        
        # Usamos radius_neighbors direto do NearestNeighbors fitted
        q = np.array([[valid_query[f] for f in self.valid_features]], dtype=float)
        qz = self._transform(pd.DataFrame(q, columns=self.valid_features))
        # radius_neighbors retorna (dists, indices) em listas
        dists, idx = self.nn.radius_neighbors(qz, radius=radius, sort_results=True)
        
        # Aplicar limite de amostras se especificado
        if max_samples is not None:
            idx = idx[0][:max_samples]
            dists = dists[0][:max_samples]
        else:
            idx = idx[0]
            dists = dists[0]
            
        res = self.df.iloc[idx].copy()
        res["_dist"] = dists
        return res if return_columns is None else res[return_columns + ["_dist"]]


def filter_similar_trades(
    trades_data: List[Dict[str, Any]], 
    query_trade: Dict[str, Any],
    features: List[str],
    k: int = 50,
    radius: Optional[float] = None,
    max_samples: int = 1000,
    scaler: str = "robust",
    metric: str = "minkowski",
    p: int = 2,
    feature_weights: Optional[List[float]] = None,
    return_columns: Optional[List[str]] = None,
    nan_threshold: float = 0.5,
    impute_strategy: str = "median"
) -> List[Dict[str, Any]]:
    """
    Filtra trades similares baseado nos indicadores de entrada.
    
    Args:
        trades_data: Lista de trades no formato JSON especificado
        query_trade: Trade de referência para buscar similares
        features: Lista de indicadores para usar na comparação (ex: ['rsi', 'adx', 'macd'])
        k: Número de vizinhos mais próximos (usado se radius=None)
        radius: Raio de busca (se especificado, usa query_radius ao invés de query_k)
        max_samples: Máximo de amostras retornadas no modo radius
        scaler: Tipo de escalonamento ('robust' ou 'standard')
        metric: Métrica de distância ('minkowski', 'cosine', 'mahalanobis')
        p: Parâmetro da distância Minkowski
        feature_weights: Pesos para cada feature
        return_columns: Colunas específicas para retornar (None = todas)
        nan_threshold: Proporção máxima de NaN permitida por feature
        impute_strategy: Estratégia de imputação ('median', 'mean', 'constant')
    
    Returns:
        Lista de trades similares no mesmo formato JSON de entrada
    """
    
    # Extrair dados de entrada dos trades
    entrada_data = []
    trades_original = []
    
    for trade in trades_data:
        if 'entrada' in trade and all(feature in trade['entrada'] for feature in features):
            # Criar linha com apenas os indicadores de entrada
            entrada_row = {feature: trade['entrada'][feature] for feature in features}
            entrada_data.append(entrada_row)
            trades_original.append(trade)
    
    if not entrada_data:
        return []
    
    # Criar DataFrame com os dados de entrada
    df_entrada = pd.DataFrame(entrada_data)
    
    # Criar instância do SimilarTrades com tratamento de NaN
    similar_trades = SimilarTrades(
        features=features,
        scaler=scaler,
        metric=metric,
        p=p,
        feature_weights=feature_weights,
        nan_threshold=nan_threshold,
        impute_strategy=impute_strategy
    )
    
    # Treinar o modelo
    similar_trades.fit(df_entrada)
    
    # Preparar query do trade de referência
    if 'entrada' not in query_trade:
        raise ValueError("Trade de referência deve ter campo 'entrada'")
    
    query_dict = {feature: query_trade['entrada'][feature] for feature in features}
    
    # Verificar se todos os features estão presentes
    missing_features = [f for f in features if f not in query_trade['entrada']]
    if missing_features:
        raise ValueError(f"Features ausentes no trade de referência: {missing_features}")
    
    # Buscar trades similares
    if radius is not None:
        similar_df = similar_trades.query_radius(
            query_dict, 
            radius=radius, 
            max_samples=max_samples,
            return_columns=return_columns
        )
    else:
        similar_df = similar_trades.query_k(
            query_dict, 
            k=k,
            return_columns=return_columns
        )
    
    # Mapear resultados de volta para os trades originais
    similar_trades_list = []
    for idx in similar_df.index:
        if idx < len(trades_original):
            trade_copy = trades_original[idx].copy()
            # Adicionar informação de distância se não estiver nas colunas de retorno
            if return_columns is None or '_dist' not in return_columns:
                trade_copy['_dist'] = float(similar_df.loc[idx, '_dist'])
            similar_trades_list.append(trade_copy)
    
    return similar_trades_list


def filter_similar_trades_batch(
    trades_data: List[Dict[str, Any]], 
    features: List[str],
    k: int = 50,
    radius: Optional[float] = None,
    max_samples: int = 1000,
    scaler: str = "robust",
    metric: str = "minkowski",
    p: int = 2,
    feature_weights: Optional[List[float]] = None,
    return_columns: Optional[List[str]] = None,
    nan_threshold: float = 0.5,
    impute_strategy: str = "median"
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Filtra trades similares para todos os trades no dataset.
    
    Args:
        trades_data: Lista de trades no formato JSON especificado
        features: Lista de indicadores para usar na comparação
        k: Número de vizinhos mais próximos
        radius: Raio de busca
        max_samples: Máximo de amostras retornadas
        scaler: Tipo de escalonamento
        metric: Métrica de distância
        p: Parâmetro da distância Minkowski
        feature_weights: Pesos para cada feature
        return_columns: Colunas específicas para retornar
        nan_threshold: Proporção máxima de NaN permitida por feature
        impute_strategy: Estratégia de imputação
    
    Returns:
        Dicionário com trades agrupados por similaridade
    """
    
    # Extrair dados de entrada
    entrada_data = []
    trades_original = []
    
    for trade in trades_data:
        if 'entrada' in trade and all(feature in trade['entrada'] for feature in features):
            entrada_row = {feature: trade['entrada'][feature] for feature in features}
            entrada_data.append(entrada_row)
            trades_original.append(trade)
    
    if not entrada_data:
        return {}
    
    # Criar DataFrame
    df_entrada = pd.DataFrame(entrada_data)
    
    # Criar e treinar modelo com tratamento de NaN
    similar_trades = SimilarTrades(
        features=features,
        scaler=scaler,
        metric=metric,
        p=p,
        feature_weights=feature_weights,
        nan_threshold=nan_threshold,
        impute_strategy=impute_strategy
    )
    similar_trades.fit(df_entrada)
    
    # Agrupar trades similares
    grupos_similares = {}
    
    for i, trade in enumerate(trades_original):
        if i >= len(df_entrada):
            continue
            
        query_dict = {feature: trade['entrada'][feature] for feature in features}
        
        # Buscar similares
        if radius is not None:
            similar_df = similar_trades.query_radius(
                query_dict, 
                radius=radius, 
                max_samples=max_samples,
                return_columns=return_columns
            )
        else:
            similar_df = similar_trades.query_k(
                query_dict, 
                k=k,
                return_columns=return_columns
            )
        
        # Criar chave única para o grupo
        trade_key = f"trade_{i}_{trade.get('symbol', 'unknown')}_{trade.get('data', 'unknown')}"
        
        # Mapear resultados
        similar_trades_list = []
        for idx in similar_df.index:
            if idx < len(trades_original):
                trade_copy = trades_original[idx].copy()
                if return_columns is None or '_dist' not in return_columns:
                    trade_copy['_dist'] = float(similar_df.loc[idx, '_dist'])
                similar_trades_list.append(trade_copy)
        
        grupos_similares[trade_key] = similar_trades_list
    
    return grupos_similares


# Exemplo de uso
if __name__ == "__main__":
    # Carregar dados reais
    dados_treino, dados_teste = load_data(None, None, 1719878400000, 1722556800000, "trades0.json")
    
    # Usar dados de teste se disponíveis, senão usar dados de treino
    exemplo_trades = dados_teste if dados_teste is not None else dados_treino
    

    print(f"Total de trades carregados: {len(exemplo_trades)}")
    if len(exemplo_trades) > 0:
        print(f"Primeiro trade: {exemplo_trades[0]['symbol']} - {exemplo_trades[0]['tipo']}")
    
    # Trade de referência para buscar similares
    trade_referencia = {
    "tipo": "VENDA",
    "symbol": "LTCUSDT",
    "precoCompra": 71.86,
    "precoVenda": 71.22,
    "valorInvestido": 52.98,
    "lucro": -0.5773389702198723,
    "taxa": 0.10548814917895909,
    "porcentagemVariacao": -0.89,
    "data": "2025-07-26T06:54:46.671Z",
    "saldoApos": 474.9657431750084,
    "entrada": {
      "timestamp": 1729797900000,
      "rsi": 57.4,
      "rsi3c": 25.574,
      "rsi5c": 35.282,
      "rsi7c": 13.596,
      "adx": 15.81,
      "adx3c": -4.277,
      "adx5c": -10.008,
      "adx7c": -22.201,
      "atr": 0.337,
      "atr3c": 0.298,
      "atr5c": -3.714,
      "roc": 0,
      "roc3c": 100,
      "roc5c": 100,
      "vwap": 0,
      "volume": -20.2,
      "volume3c": 72.532,
      "volume5c": 65.541,
      "volume7c": 67.287,
      "obv": -106.75,
      "obv3c": 44.917,
      "obv5c": 68.301,
      "obv7c": 61.936,
      "pb": 0.77,
      "pb3c": 381.25,
      "pb5c": 234.783,
      "pb7c": 40,
      "bandwidth": 66737.17626255639,
      "bandwidth3c": 3.096,
      "bandwidth5c": -34.811,
      "bandwidth7c": -43.668,
      "macd": 0.045,
      "macd3c": 125,
      "macd5c": -8.163,
      "macd7c": -57.944,
      "histograma": -0.014,
      "histograma3c": 73.585,
      "histograma5c": 72,
      "histograma7c": -7.692,
      "signal": 0.06,
      "signal3c": -17.808,
      "signal5c": -40,
      "signal7c": -50,
      "mfi": 40.23,
      "mfi3c": -5.14,
      "mfi5c": -12.372,
      "mfi7c": -12.979,
      "estocasticoK": 63.63636363636363,
      "estocasticoK3c": 133.333,
      "estocasticoK7c": 154.545,
      "estocasticoD": 45.454545454545446,
      "estocasticoD3c": 150,
      "estocasticoD5c": 277.622,
      "estocasticoD7c": 31.313,
      "force5m20": 0.01,
      "force15m20": 0.08,
      "force30m20": 0.1,
      "force5m9": 0.03,
      "force15m9": 0.06,
      "force30m9": 0.15,
      "force5mBtc": 0.05,
      "force15mBtc": 0.08,
      "force30mBtc": 0.15,
      "force5m9Btc": 0.08,
      "force15m9Btc": 0.09,
      "force30m9Btc": 0.14,
      "emAlta": 0,
      "emAlta5m": 1,
      "emAlta15m": 1,
      "emAlta30m": 0,
      "emAltaBtc": 1,
      "emAlta5mBtc": 1,
      "emAlta15mBtc": 1,
      "emAlta30mBtc": 1,
      "adx30mBtc": 31.811003442142084,
      "adx15mBtc": 29.71655517261155,
      "mm20": 0.25,
      "mm50": 0.37,
      "lat10": 1,
      "lat15": 1,
      "lat20": 1,
      "lat10BTC": 2,
      "lat15BTC": 2,
      "lat20BTC": 3
    },
    "saida": {
    }
  }
    
    # Features para usar na comparação
    features = ['adx30mBtc', 'emAlta15mBtc']
    
    print("\n=== Exemplo de uso das funções de filtro por similaridade ===\n")
    
    # Exemplo 1: Buscar trades similares usando k vizinhos mais próximos
    print("1. Buscando 3 trades mais similares:")
    try:
        trades_similares = filter_similar_trades(
            trades_data=exemplo_trades,
            query_trade=trade_referencia,
            features=features,
            k=3,
            nan_threshold=0.3,  # Remover features com mais de 30% de NaN
            impute_strategy="median"
        )
        
        for i, trade in enumerate(trades_similares):
            print(f"   Trade {i+1}: {trade['symbol']} - Distância: {trade.get('_dist', 'N/A'):.4f}")
    except Exception as e:
        print(f"   Erro: {e}")
    
    print("\n2. Buscando trades similares usando raio de busca:")
    try:
        trades_raio = filter_similar_trades(
            trades_data=exemplo_trades,
            query_trade=trade_referencia,
            features=features,
            radius=0.1,
            max_samples=None,
            nan_threshold=0.3,
            impute_strategy="median"
        )
        
        print("Total de trades similares: ", len(trades_raio))

        # for i, trade in enumerate(trades_raio):
        #     print(f"   Trade {i+1}: {trade['symbol']} - Distância: {trade.get('_dist', 'N/A'):.4f}")
    except Exception as e:
        print(f"   Erro: {e}")
    
    # print("\n3. Agrupando todos os trades por similaridade:")
    # try:
    #     grupos = filter_similar_trades_batch(
    #         trades_data=exemplo_trades,
    #         features=features,
    #         k=2,
    #         nan_threshold=0.3,
    #         impute_strategy="median"
    #     )
        
    #     for grupo_key, trades_grupo in grupos.items():
    #         print(f"   Grupo: {grupo_key}")
    #         for trade in trades_grupo:
    #             print(f"     - {trade['symbol']} (dist: {trade.get('_dist', 'N/A'):.4f})")
    # except Exception as e:
    #     print(f"   Erro: {e}")