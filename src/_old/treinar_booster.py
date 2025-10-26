# treinar_booster.py
# Exemplo de como carregar e usar o modelo salvo pelo corefinder

import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error

def carregar_modelo(model_path, meta_path):
    """
    Carrega o modelo XGBoost e seus metadados
    
    Args:
        model_path: Caminho para o arquivo .json do modelo
        meta_path: Caminho para o arquivo .meta.json com metadados
    
    Returns:
        tuple: (modelo_xgb, metadados_dict)
    """
    # Carregar modelo
    bst = xgb.Booster()
    bst.load_model(model_path)
    
    # Carregar metadados
    with open(meta_path, 'r') as f:
        meta = json.load(f)
    
    return bst, meta

def preparar_dados_novos(df_novo, features_modelo, use_atr_target=False, atr_col=None):
    """
    Prepara novos dados para predição usando as features do modelo
    
    Args:
        df_novo: DataFrame com os dados novos
        features_modelo: Lista de features usadas no modelo
        use_atr_target: Se o modelo foi treinado com alvo normalizado por ATR
        atr_col: Nome da coluna ATR (se aplicável)
    
    Returns:
        tuple: (X_preparado, y_normalizado, atr_values)
    """
    # Selecionar apenas as features do modelo
    X = df_novo[features_modelo].dropna()
    
    if use_atr_target and atr_col and atr_col in df_novo.columns:
        # Se o modelo foi treinado com alvo normalizado por ATR
        atr_values = df_novo[atr_col].loc[X.index]
        return X, None, atr_values
    else:
        return X, None, None

def fazer_predicao(bst, X, atr_values=None, clip_atr=None):
    """
    Faz predição usando o modelo carregado
    
    Args:
        bst: Modelo XGBoost carregado
        X: Features para predição
        atr_values: Valores de ATR (se aplicável)
        clip_atr: Valor de clipping do ATR (se aplicável)
    
    Returns:
        array: Predições
    """
    # Converter para DMatrix
    dtest = xgb.DMatrix(X.values)
    
    # Fazer predição
    predicoes = bst.predict(dtest)
    
    # Se o modelo foi treinado com alvo normalizado por ATR, converter de volta
    if atr_values is not None:
        predicoes = predicoes * atr_values.values
        
        # Aplicar clipping se especificado
        if clip_atr is not None:
            predicoes = np.clip(predicoes, -clip_atr * atr_values.values, clip_atr * atr_values.values)
    
    return predicoes

def avaliar_modelo(bst, X, y_true, topk_frac=0.20):
    """
    Avalia o modelo em dados de teste
    
    Args:
        bst: Modelo XGBoost
        X: Features de teste
        y_true: Valores reais
        topk_frac: Fração para cálculo do Top-K
    
    Returns:
        dict: Métricas de avaliação
    """
    predicoes = bst.predict(xgb.DMatrix(X.values))
    
    # RMSE
    rmse = float(np.sqrt(mean_squared_error(y_true, predicoes)))
    
    # Top-K
    k = max(1, int(len(predicoes) * topk_frac))
    idx_sorted = np.argsort(predicoes)[::-1]
    idx_topk = idx_sorted[:k]
    topk_mean = float(np.mean(y_true.iloc[idx_topk]))
    
    return {
        'rmse': rmse,
        'topk_mean': topk_mean,
        'topk_frac': topk_frac
    }

# ===========================
# Exemplo de uso
# ===========================

if __name__ == "__main__":
    print("🔍 Listando modelos disponíveis...")
    modelos_disponiveis = listar_modelos_disponiveis()
    
    if not modelos_disponiveis:
        print("❌ Nenhum modelo encontrado!")
        print("💡 Execute primeiro o xgb4-corefinder10.py para gerar modelos")
        exit()
    
    print(f"\n📁 Modelos disponíveis ({len(modelos_disponiveis)} timestamps):")
    
    for timestamp, info in modelos_disponiveis.items():
        print(f"\n🕐 {timestamp}:")
        if 'resumo' in info:
            resumo = info['resumo']
            print(f"   📊 Total de modelos: {resumo.get('total_modelos', 'N/A')}")
            print(f"   🏆 Melhor score: {resumo.get('melhor_score', 'N/A'):.6f}")
            
            for modelo in resumo.get('modelos', [])[:3]:  # Mostrar apenas os 3 primeiros
                print(f"   #{modelo['rank']} {modelo['core_inicial']} (Score: {modelo['score']:.6f})")
        else:
            for modelo in info['modelos'][:3]:  # Mostrar apenas os 3 primeiros
                print(f"   - {modelo['core_inicial']}")
    
    # Exemplo: carregar o melhor modelo do timestamp mais recente
    timestamp_mais_recente = max(modelos_disponiveis.keys())
    info_recente = modelos_disponiveis[timestamp_mais_recente]
    
    if 'resumo' in info_recente and info_recente['resumo']['modelos']:
        melhor_modelo = info_recente['resumo']['modelos'][0]  # Primeiro é o melhor
        model_path = melhor_modelo['model_path']
        meta_path = melhor_modelo['meta_path']
        
        print(f"\n🔧 Carregando melhor modelo de {timestamp_mais_recente}...")
        
        try:
            # Carregar modelo e metadados
            bst, meta = carregar_modelo(model_path, meta_path)
            
            print(f"✅ Modelo carregado com sucesso!")
            print(f"📋 Core inicial: {meta['core_inicial']}")
            print(f"📋 Features: {meta['features']}")
            print(f"🎯 Critério: {meta['select_by']}")
            print(f"📊 Performance treino - RMSE: {meta['rmse_final']:.4f}, TopK: {meta['topk_final']:.4f}")
            print(f"📊 Performance teste - RMSE: {meta['rmse_teste']:.4f}, TopK: {meta['topk_teste']:.4f}")
            
            # Exemplo: carregar dados novos (substitua pelo seu arquivo)
            print("\n📊 Carregando dados para predição...")
            
            # Aqui você carregaria seus dados novos
            # Exemplo:
            # with open("trades.json", "r") as f:
            #     raw = json.load(f)
            # entradas = [x["entrada"] for x in raw["data"]]
            # df_novo = pd.DataFrame(entradas)
            
            # Preparar dados
            # X_novo, _, atr_values = preparar_dados_novos(
            #     df_novo, 
            #     meta['features'],
            #     use_atr_target=meta['use_atr_target'],
            #     atr_col=meta['atr_col']
            # )
            
            # Fazer predição
            # predicoes = fazer_predicao(
            #     bst, 
            #     X_novo, 
            #     atr_values=atr_values,
            #     clip_atr=meta.get('clip_atr')
            # )
            
            # print(f"🎯 Predições feitas: {len(predicoes)} valores")
            # print(f"📈 Média das predições: {np.mean(predicoes):.4f}")
            # print(f"📊 Desvio padrão: {np.std(predicoes):.4f}")
            
            print("\n✅ Exemplo de uso configurado!")
            print("💡 Descomente as linhas de exemplo para usar com seus dados")
            
        except FileNotFoundError as e:
            print(f"❌ Erro: Arquivo não encontrado - {e}")
        except Exception as e:
            print(f"❌ Erro ao carregar modelo: {e}")
    else:
        print(f"\n⚠️  Nenhum modelo válido encontrado em {timestamp_mais_recente}")

# ===========================
# Função para uso em produção
# ===========================

def listar_modelos_disponiveis():
    """
    Lista todos os modelos disponíveis na pasta modelos/
    
    Returns:
        dict: Dicionário com timestamps e modelos disponíveis
    """
    import os
    import glob
    
    modelos_disponiveis = {}
    
    if not os.path.exists("modelos"):
        print("❌ Pasta 'modelos' não encontrada")
        return modelos_disponiveis
    
    # Buscar todas as pastas de timestamp
    timestamp_dirs = glob.glob("modelos/*/")
    
    for timestamp_dir in timestamp_dirs:
        timestamp = os.path.basename(os.path.dirname(timestamp_dir))
        
        # Buscar arquivos de resumo
        resumo_files = glob.glob(f"{timestamp_dir}resumo_modelos.json")
        
        if resumo_files:
            try:
                with open(resumo_files[0], 'r') as f:
                    resumo = json.load(f)
                
                modelos_disponiveis[timestamp] = {
                    'resumo': resumo,
                    'modelos': resumo.get('modelos', [])
                }
            except Exception as e:
                print(f"⚠️  Erro ao ler resumo de {timestamp}: {e}")
        else:
            # Se não há resumo, listar arquivos .json manualmente
            model_files = glob.glob(f"{timestamp_dir}model_core_*.json")
            modelos = []
            
            for model_file in model_files:
                model_name = os.path.basename(model_file).replace('.json', '')
                core_inicial = model_name.split('_')[2]  # model_core_CORE_TIMESTAMP
                
                modelos.append({
                    'core_inicial': core_inicial,
                    'model_path': model_file,
                    'meta_path': model_file.replace('.json', '.meta.json')
                })
            
            modelos_disponiveis[timestamp] = {
                'modelos': modelos
            }
    
    return modelos_disponiveis

def usar_modelo_producao(model_path, meta_path, dados_novos):
    """
    Função simplificada para usar o modelo em produção
    
    Args:
        model_path: Caminho para o modelo .json
        meta_path: Caminho para os metadados .meta.json
        dados_novos: DataFrame com dados novos
    
    Returns:
        array: Predições
    """
    # Carregar modelo
    bst, meta = carregar_modelo(model_path, meta_path)
    
    # Preparar dados
    X_novo, _, atr_values = preparar_dados_novos(
        dados_novos,
        meta['features'],
        use_atr_target=meta['use_atr_target'],
        atr_col=meta['atr_col']
    )
    
    # Fazer predição
    predicoes = fazer_predicao(
        bst,
        X_novo,
        atr_values=atr_values,
        clip_atr=meta.get('clip_atr')
    )
    
    return predicoes
