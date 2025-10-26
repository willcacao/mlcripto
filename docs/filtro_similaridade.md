# Filtro de Trades por Similaridade

Este módulo permite filtrar trades similares baseado nos indicadores técnicos de entrada, usando algoritmos de machine learning para encontrar padrões similares.

## Funcionalidades

- **Busca por k-vizinhos mais próximos**: Encontra os k trades mais similares
- **Busca por raio**: Encontra todos os trades dentro de um raio de similaridade
- **Agrupamento em lote**: Agrupa todos os trades por similaridade
- **Múltiplas métricas de distância**: Euclidiana, Manhattan, Cosseno, Mahalanobis
- **Escalonamento robusto**: Lida bem com outliers nos dados

## Formato dos Dados

Os dados devem estar no formato JSON com a seguinte estrutura:

```json
{
  "tipo": "VENDA",
  "symbol": "SOLUSDT",
  "precoCompra": 135.27,
  "precoVenda": 134.04,
  "valorInvestido": 100,
  "lucro": -1.1083832335329475,
  "taxa": 0.199090707473941,
  "porcentagemVariacao": -0.91,
  "data": "2025-07-26T04:33:48.567Z",
  "saldoApos": 998.891616766467,
  "entrada": {
    "timestamp": 1720116000000,
    "rsi": 57.59,
    "rsi3c": 12.196,
    "adx": 17.27,
    "adx3c": -1.364,
    "atr": 0.367,
    "atr3c": -6.138,
    "macd": 0.121,
    "macd3c": 1.681,
    "mfi": 61.19,
    "mfi3c": 0.625
  },
  "saida": {
    "timestamp": 1720116900000,
    "volume": 133.19,
    "volume3c": 657.747
  }
}
```

## Uso Básico

### 1. Buscar Trades Similares

```python
from src.getSomeTrades import filter_similar_trades

# Lista de trades (formato JSON)
trades_data = [...]  # seus dados aqui

# Trade de referência
trade_referencia = {
    "entrada": {
        "rsi": 58.0,
        "rsi3c": 12.0,
        "adx": 18.0,
        "adx3c": -1.5,
        "atr": 0.4,
        "atr3c": -6.0,
        "macd": 0.12,
        "macd3c": 1.7,
        "mfi": 60.0,
        "mfi3c": 0.6
    }
}

# Features para comparar
features = ['rsi', 'rsi3c', 'adx', 'adx3c', 'atr', 'atr3c', 'macd', 'macd3c', 'mfi', 'mfi3c']

# Buscar 10 trades mais similares
trades_similares = filter_similar_trades(
    trades_data=trades_data,
    query_trade=trade_referencia,
    features=features,
    k=10
)

# Cada trade retornado terá um campo '_dist' com a distância calculada
for trade in trades_similares:
    print(f"{trade['symbol']}: distância = {trade['_dist']:.4f}")
```

### 2. Busca por Raio

```python
# Buscar trades dentro de um raio de similaridade
trades_raio = filter_similar_trades(
    trades_data=trades_data,
    query_trade=trade_referencia,
    features=features,
    radius=1.5,  # raio no espaço escalado
    max_samples=50  # máximo de trades retornados
)
```

### 3. Agrupamento em Lote

```python
from src.getSomeTrades import filter_similar_trades_batch

# Agrupar todos os trades por similaridade
grupos = filter_similar_trades_batch(
    trades_data=trades_data,
    features=features,
    k=5  # 5 trades mais similares para cada trade
)

# Cada grupo contém trades similares
for grupo_key, trades_grupo in grupos.items():
    print(f"Grupo: {grupo_key}")
    for trade in trades_grupo:
        print(f"  - {trade['symbol']} (dist: {trade['_dist']:.4f})")
```

## Parâmetros Avançados

### Métricas de Distância

- **`metric="minkowski"`** (padrão): Distância euclidiana (p=2) ou Manhattan (p=1)
- **`metric="cosine"`**: Similaridade do cosseno
- **`metric="mahalanobis"`**: Distância de Mahalanobis (considera correlações)

### Escalonamento

- **`scaler="robust"`** (padrão): Usa mediana e IQR, bom para outliers
- **`scaler="standard"`**: Usa média e desvio padrão (z-score)

### Pesos de Features

```python
# Dar mais peso para RSI e ADX
feature_weights = [2.0, 1.5, 2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
# features = ['rsi', 'rsi3c', 'adx', 'adx3c', 'atr', 'atr3c', 'macd', 'macd3c', 'mfi', 'mfi3c']

trades_similares = filter_similar_trades(
    trades_data=trades_data,
    query_trade=trade_referencia,
    features=features,
    feature_weights=feature_weights,
    k=10
)
```

## Exemplos de Features Comuns

### Indicadores Básicos
```python
features_basicos = ['rsi', 'adx', 'macd', 'mfi', 'atr']
```

### Indicadores com Variação
```python
features_completos = [
    'rsi', 'rsi3c', 'rsi5c', 'rsi7c',
    'adx', 'adx3c', 'adx5c', 'adx7c',
    'macd', 'macd3c', 'macd5c', 'macd7c',
    'mfi', 'mfi3c', 'mfi5c', 'mfi7c',
    'atr', 'atr3c', 'atr5c', 'atr7c'
]
```

### Indicadores de Volume
```python
features_volume = ['volume', 'volume3c', 'volume5c', 'volume7c', 'obv', 'obv3c']
```

## Dicas de Uso

1. **Escolha features relevantes**: Use apenas indicadores que fazem sentido para sua estratégia
2. **Teste diferentes métricas**: Experimente euclidiana vs cosseno vs Mahalanobis
3. **Ajuste o raio/k**: Comece com valores conservadores e ajuste conforme necessário
4. **Use pesos**: Dê mais importância para indicadores mais relevantes
5. **Monitore a distância**: Trades com distância muito alta podem não ser realmente similares

## Tratamento de Erros

- Trades sem os indicadores especificados são automaticamente filtrados
- Valores nulos são removidos antes do processamento
- Se não houver trades válidos, retorna lista vazia
- Erro é lançado se o trade de referência não tiver os indicadores necessários


