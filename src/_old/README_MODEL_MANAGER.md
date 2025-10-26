# Gerenciador de Modelos - Documentação

## 📋 Visão Geral

Este sistema permite gerenciar múltiplos modelos de machine learning e fazer predições em tempo real para trades individuais. É ideal para simulações de trading onde você precisa avaliar dados de trades específicos usando um ou múltiplos modelos.

## 🚀 Características Principais

- **Gerenciamento Dinâmico**: Carrega e gerencia múltiplos modelos automaticamente
- **Predições Individuais**: Faz predições para trades específicos (não em lotes)
- **Consenso de Modelos**: Combina predições de múltiplos modelos usando diferentes métodos
- **Cache Inteligente**: Mantém modelos na memória para predições rápidas
- **Flexibilidade**: Pode usar 1 modelo ou 10+ modelos simultaneamente

## 📁 Estrutura de Arquivos

```
src/
├── model_manager.py          # Gerenciador principal de modelos
├── exemplo_tempo_real.py     # Exemplo avançado com simulação
├── uso_producao.py          # Exemplo simples para produção
└── README_MODEL_MANAGER.md  # Esta documentação
```

## 🔧 Instalação e Configuração

### Pré-requisitos
```bash
pip install xgboost pandas numpy
```

### Estrutura de Modelos
Os modelos devem estar organizados na pasta `modelos/` com a seguinte estrutura:
```
modelos/
├── 15_08_25-10-36/
│   ├── model_core_rsi_15_08_25-10-36.json
│   ├── model_core_rsi_15_08_25-10-36.meta.json
│   └── resumo_modelos.json
├── 15_08_25-10-40/
│   ├── model_core_atr_15_08_25-10-40.json
│   ├── model_core_atr_15_08_25-10-40.meta.json
│   └── resumo_modelos.json
```

## 📖 Uso Básico

### 1. Uso Simples (Recomendado para Produção)

```python
from uso_producao import PreditorTrades

# Inicializar preditor (carrega automaticamente os melhores modelos)
preditor = PreditorTrades()

# Dados de um trade específico
dados_trade = {
    'rsi_14': 65.5,
    'rsi_21': 58.2,
    'macd': 0.15,
    'macd_signal': 0.12,
    'bb_upper': 1.0250,
    'bb_lower': 1.0150,
    'bb_middle': 1.0200,
    'atr_14': 0.0025,
    'volume': 1000000,
    'price': 1.0200
}

# Fazer predição com consenso de modelos
resultado = preditor.predizer_trade(dados_trade, usar_consenso=True)

if resultado['sucesso']:
    print(f"Predição: {resultado['predicao']:.6f}")
    print(f"Sinal: {resultado['sinal']}")
    print(f"Confiança: {resultado['confianca']:.6f}")
```

### 2. Uso Avançado (Controle Total)

```python
from model_manager import GerenciadorModelos

# Criar gerenciador
gerenciador = GerenciadorModelos()

# Listar modelos disponíveis
modelos_disponiveis = gerenciador.listar_modelos_disponiveis()

# Carregar modelos específicos
modelo1 = gerenciador.carregar_modelo('15_08_25-10-36', rank=0)
modelo2 = gerenciador.carregar_modelo('15_08_25-10-40', rank=0)

# Fazer predição com modelo específico
resultado = gerenciador.predizer_trade(modelo1, dados_trade)

# Fazer predição com consenso
consenso = gerenciador.predizer_trade_consenso(
    dados_trade, 
    metodo_consenso='peso_score'
)
```

## 🎯 Métodos de Predição

### 1. Predição Individual
Usa apenas um modelo específico:
```python
resultado = gerenciador.predizer_trade('nome_modelo', dados_trade)
```

### 2. Predição com Consenso
Combina múltiplos modelos usando diferentes métodos:

- **Média**: `metodo_consenso='media'`
- **Mediana**: `metodo_consenso='mediana'`
- **Peso por Score**: `metodo_consenso='peso_score'` (recomendado)

```python
consenso = gerenciador.predizer_trade_consenso(
    dados_trade, 
    metodo_consenso='peso_score'
)
```

## 📊 Estrutura de Dados

### Dados de Entrada (Trade)
```python
dados_trade = {
    'rsi_14': 65.5,           # RSI 14 períodos
    'rsi_21': 58.2,           # RSI 21 períodos
    'macd': 0.15,             # MACD
    'macd_signal': 0.12,      # Sinal do MACD
    'bb_upper': 1.0250,       # Banda superior Bollinger
    'bb_lower': 1.0150,       # Banda inferior Bollinger
    'bb_middle': 1.0200,      # Banda média Bollinger
    'atr_14': 0.0025,         # ATR 14 períodos
    'volume': 1000000,        # Volume
    'price': 1.0200,          # Preço atual
    # ... outras features conforme necessário
}
```

### Resultado da Predição
```python
{
    'sucesso': True,
    'predicao': 0.002345,     # Valor da predição
    'sinal': 'COMPRA',        # COMPRA, VENDA ou NEUTRO
    'confianca': 0.002345,    # Valor absoluto da predição
    'num_modelos': 3,         # Número de modelos usados
    'desvio_padrao': 0.000123, # Desvio padrão das predições
    'metodo': 'consenso_peso_score'
}
```

## 🔄 Uso em Tempo Real

### Simulação de Trading
```python
from exemplo_tempo_real import SimuladorTradesTempoReal

# Criar simulador
simulador = SimuladorTradesTempoReal(gerenciador)

# Simular sessão de trading
resultados = simulador.simular_sessao_trading(
    num_trades=10,
    intervalo_segundos=2.0,
    usar_consenso=True
)
```

### API Simples
```python
# Inicializar uma vez
preditor = PreditorTrades()

# Função para ser chamada a cada trade
def processar_trade_tempo_real(dados_trade):
    return preditor.predizer_trade(dados_trade, usar_consenso=True)

# Usar em loop de trading
while True:
    dados_novos = obter_dados_trade()  # Sua função
    resultado = processar_trade_tempo_real(dados_novos)
    
    if resultado['sucesso']:
        tomar_decisao(resultado['sinal'], resultado['confianca'])
    
    time.sleep(1)  # Aguardar próximo tick
```

## ⚙️ Configurações Avançadas

### Carregar Modelos Específicos
```python
# Carregar apenas os 5 melhores modelos
modelos = gerenciador.carregar_melhores_modelos(5)

# Carregar modelo específico
modelo = gerenciador.carregar_modelo('15_08_25-10-36', rank=0)
```

### Gerenciar Cache
```python
# Descarregar modelo específico
gerenciador.descarregar_modelo('nome_modelo')

# Limpar todos os modelos
gerenciador.limpar_cache()
```

### Informações dos Modelos
```python
# Listar modelos carregados
modelos = gerenciador.listar_modelos_carregados()

# Informações detalhadas
info = gerenciador.obter_info_modelo('nome_modelo')
```

## 🚨 Tratamento de Erros

O sistema inclui tratamento robusto de erros:

```python
resultado = preditor.predizer_trade(dados_trade)

if not resultado['sucesso']:
    print(f"Erro: {resultado['erro']}")
    # Tratar erro apropriadamente
else:
    # Usar predição
    usar_predicao(resultado['predicao'])
```

## 📈 Exemplos de Uso

### Exemplo 1: Predição Simples
```bash
python src/uso_producao.py
```

### Exemplo 2: Simulação Avançada
```bash
python src/exemplo_tempo_real.py
```

### Exemplo 3: Gerenciador Direto
```bash
python src/model_manager.py
```

## 🔍 Debugging e Logs

O sistema usa logging para facilitar o debug:

```python
import logging
logging.basicConfig(level=logging.INFO)

# Agora você verá logs detalhados das operações
gerenciador = GerenciadorModelos()
```

## 📝 Notas Importantes

1. **Features**: Certifique-se de que todos os dados do trade contenham as features necessárias para os modelos
2. **ATR**: Se os modelos foram treinados com normalização ATR, inclua a coluna `atr_14` nos dados
3. **Performance**: O sistema mantém modelos na memória para predições rápidas
4. **Escalabilidade**: Pode gerenciar de 1 a dezenas de modelos simultaneamente

## 🤝 Contribuição

Para adicionar novos modelos:
1. Coloque os arquivos `.json` e `.meta.json` na pasta `modelos/`
2. Execute o sistema para carregar automaticamente
3. Use `gerenciador._atualizar_modelos_disponiveis()` se necessário

## 📞 Suporte

Para dúvidas ou problemas:
1. Verifique se os modelos estão na estrutura correta
2. Confirme se todas as features necessárias estão presentes
3. Verifique os logs para mensagens de erro detalhadas
