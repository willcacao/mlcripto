import os
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime
from xgboost import XGBRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# ===========================
# Configurações iniciais
# ===========================
N_SPLITS = 5
SEED = 42
TESTE_COM_INDICADORES = True  # Se False, usa todos os indicadores no core e para

def timestamp():
    return datetime.now().strftime("%d_%m_%y-%H-%M")

# ===========================
# Carregamento e pré-processamento
# ===========================
with open("trades.json", "r") as f:
    raw = json.load(f)

entradas = [x["entrada"] for x in raw["data"]]
variacoes = [x["porcentagemVariacao"] for x in raw["data"]]

# DataFrame principal
X_full = pd.DataFrame(entradas)
y = np.array(variacoes)

# Remove colunas 100% nulas
X_full.dropna(axis=1, how="all", inplace=True)

# ===========================
# Função para avaliar RMSE com KFold
# ===========================
def avaliar_rmse(model, X, y):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    rmses = []
    for train_idx, test_idx in kf.split(X):
        model.fit(X.iloc[train_idx], y[train_idx])
        y_pred = model.predict(X.iloc[test_idx])
        rmse = mean_squared_error(y[test_idx], y_pred, squared=False)
        rmses.append(rmse)
    return np.mean(rmses)

# ===========================
# Processo de seleção do core
# ===========================
core = []
colunas = list(X_full.columns)
melhor_rmse = float("inf")

resultados = []

while TESTE_COM_INDICADORES and len(colunas) > 0:
    print("\n🔍 Nova rodada de testes com core:", core)
    melhorias = []
    for indicador in colunas:
        colunas_teste = core + [indicador]

        # Filtra apenas colunas que realmente existem no dataframe
        colunas_validas = [col for col in colunas_teste if col in X_full.columns]

        if not colunas_validas:
            print(f"⚠️  Nenhuma das colunas de teste existe no dataframe: {colunas_teste}")
            continue  # pula esse teste

        # Aplica dropna SOMENTE nas colunas usadas na rodada
        X_teste = X_full[colunas_teste].dropna()
        y_teste = y[X_teste.index]

        if len(X_teste) < N_SPLITS:
            print(f"⛔ Ignorado {indicador} (poucos dados após remoção de NaNs)")
            continue

        modelo = XGBRegressor(n_estimators=100, random_state=SEED, verbosity=0)
        rmse = avaliar_rmse(modelo, X_teste, y_teste)
        melhorias.append((indicador, rmse))
        print(f"Testando com {len(colunas_teste)} indicadores: {colunas_teste} -> RMSE = {rmse:.4f}")

    if not melhorias:
        print("⚠️ Nenhuma melhoria possível, encerrando...")
        break

    melhorias.sort(key=lambda x: x[1])
    melhor_indicador, novo_rmse = melhorias[0]

    if novo_rmse < melhor_rmse:
        core.append(melhor_indicador)
        colunas.remove(melhor_indicador)
        melhor_rmse = novo_rmse
        print(f"✔️  Indicador adicionado: {melhor_indicador} | Novo RMSE: {melhor_rmse:.4f}")
        resultados.append({"indicador": melhor_indicador, "rmse": melhor_rmse})
    else:
        print("✅ RMSE não melhorou com nenhum novo indicador. Processo encerrado.")
        break

# ===========================
# Salvamento dos resultados
# ===========================
os.makedirs("relatorios", exist_ok=True)
file_path = f"relatorios/corefinder_{timestamp()}.csv"
pd.DataFrame(resultados).to_csv(file_path, index=False)

print("\n🏁 Processo finalizado. Melhor conjunto de indicadores:")
print(core)
print(f"📄 Resultados salvos em: {file_path}")
