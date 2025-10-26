import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import xgboost as xgb

def process_trades_data():
    """Processa dados dos trades linha por linha, removendo trades com dados não numéricos"""
    
    # Carregar dados originais
    with open('trades.json', 'r', encoding='utf-8') as f:
        raw = json.load(f)
    
    print(f"Total de trades originais: {len(raw['data'])}")
    
    processed_data = []
    removed_count = 0
    
    for i, trade in enumerate(raw['data']):
        try:
            # Extrair target (porcentagemVariacao)
            target = float(trade['porcentagemVariacao'])
            
            # Extrair indicadores da entrada
            features = {}
            for key, value in trade['entrada'].items():
                # Verificar se é numérico e não nulo
                if value is not None and isinstance(value, (int, float)):
                    features[f'entrada.{key}'] = float(value)
                else:
                    raise ValueError(f'Valor não numérico em {key}: {value}')
            
            # Adicionar à lista se tudo estiver OK
            row = {'porcentagemVariacao': target, **features}
            processed_data.append(row)
            
        except (ValueError, TypeError, KeyError) as e:
            removed_count += 1
            if removed_count <= 5:  # Mostrar apenas os primeiros 5 erros
                print(f"Trade {i} removido: {e}")
            continue
    
    print(f"\nTrades processados: {len(processed_data)}")
    print(f"Trades removidos: {removed_count}")
    
    # Criar DataFrame
    df = pd.DataFrame(processed_data)
    print(f"DataFrame final: {df.shape}")
    
    # Separar features e target
    indicator_cols = [c for c in df.columns if c.startswith('entrada.')]
    X = df[indicator_cols]
    y = df['porcentagemVariacao']
    
    print(f"Features: {X.shape[1]} colunas")
    print(f"Target: {y.shape[0]} valores")
    
    # Dividir em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    print(f"\nTreino: {X_train.shape}")
    print(f"Teste: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test, df

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, df = process_trades_data()
    
    # Testar treinamento do XGBoost
    print("\nTestando treinamento do XGBoost...")
    xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,
        seed=42
    )
    xgb_model.fit(X_train, y_train)
    print("✅ XGBoost treinado com sucesso!") 