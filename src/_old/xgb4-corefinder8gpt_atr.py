
# xgb4-corefinder3_ok_patched.py
# Ajustes focados em: validação temporal, checagens, early stopping, logs práticos e estabilidade do loop.
# Mantive sua lógica central (testar 1 indicador-base, ir adicionando, reciclar e registrar).
# Comentários em PT-BR e sem jargão pesado.

import os
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime
import xgboost as xgb
from xgboost import XGBRegressor
#from xgboost.callback import EarlyStopping  # opcional: EvaluationMonitor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
np.random.seed(42)

# ===========================
# Configurações
# ===========================
N_SPLITS = 5                 # ↑ = validação mais robusta | ↓ = mais lento (4–6 é bom)
SEED = 42
TESTE_COM_INDICADORES = True # False => não tenta adicionar indicadores (avalia somente o core atual)
EARLY_STOP_ROUNDS = 50       # 20–100; ↑ evita overfit, mas pode parar cedo demais
TOPK_FRAC = 0.20             # 0.10–0.30; fração usada no Top-K
MAX_RODADAS = 100            # trava dura p/ não ficar infinito
PACIENCIA = 2                # 2–6; quantas rodadas sem melhora antes de parar
USAR_FILTRO_CORR = False     # True pra cortar duplicadas 3c/5c/7c
CORR_THR = 0.97              # 0.95–0.99 (mais baixo = mais agressivo)

# Parâmetros do XGBoost (conservadores e estáveis)
XGB_PARAMS = {
    'n_estimators': 800,                # 400–1200
    'max_depth': 5,                     # 4–6
    'learning_rate': 0.05,              # 0.03–0.10
    'random_state': 42,                 # 42 = semente fixa para reprodução
    'subsample': 0.8,                   # 0.6–0.9
    'colsample_bytree': 0.8,            # 0.6–0.9
    'reg_lambda': 1.0,                  # 0.5–2.0
    'reg_alpha': 0.0,                   # 0.0–0.5
    'n_jobs': -1,                       # -1 = usar todos os núcleos
    'verbosity': 0,                     # 0 = silencioso
    'objective': 'reg:squarederror',    # garante objetivo de regressão
    'eval_metric': 'rmse',              # define a métrica aqui (não no fit)
}


# === Alvo por ATR (normalização opcional) ===
USE_ATR_TARGET = True        # True = treina com y/atr; False = y bruto
ATR_COL = 'atr'              # nome da coluna com ATR normalizado (ex.: ATR/close)
ATR_SHIFT_DECISAO = 0        # 0: decisão no close(t) usa ATR(t); se decidir no open(t): 1
EPS_VOL = 1e-8
EVAL_TOPK_ON_RAW = False     # (patch mínimo) Top-K será no mesmo 'y' usado

MIN_CORE_FOR_RECYCLE = 4          # reciclar só quando core tiver pelo menos 4
FIXAR_SEMENTE_NO_CORE = True      # nunca remover o indicador semente

# Validação interna (dentro do treino)
VAL_FRAC = 0.15               # parte do treino reservada pra validação (0.10–0.20)
MIN_VAL_SAMPLES = 50          # mínimo de amostras na validação (20–100)
MIN_TRAIN_SAMPLES = 20        # se tiver menos que isso, pula a dobra


# ⭐ Critério de seleção
SELECT_BY = "score"             # "rmse" | "topk" | "score"
W_TOPK = 1.0                    # peso do Top-K no score híbrido
# Perfil alternativo (mais conservador no TopK)
# W_TOPK = 0.5
EPS_IMPROVE = 1e-6              # tolerância pra considerar uma melhora de RMSE

def chave(m):
    _, rmse, topk = m
    if SELECT_BY == "rmse":
        return (rmse, )
    if SELECT_BY == "topk":
        return (-topk, )
    # híbrido: menor (rmse - W*topk) vence
    return (rmse - W_TOPK * topk, )

def calc_score(rmse, topk):
    """
    Retorna um número onde 'menor é melhor' para qualquer critério.
    - rmse: usa o próprio rmse
    - topk: usa -topk (assim, maior TopK vira menor score)
    - score: híbrido rmse - W_TOPK * topk
    """
    if SELECT_BY == "rmse":
        return rmse
    elif SELECT_BY == "topk":
        return -topk
    else:  # híbrido
        return rmse - W_TOPK * topk

def is_better(new_score, best_score, eps=EPS_IMPROVE):
    # “melhor” = score menor que o melhor atual, com margem eps
    return new_score < (best_score - eps)

def treinar_booster(X_tr2, y_tr2, X_val, y_val):
    dtrain = xgb.DMatrix(X_tr2, label=y_tr2)
    dval   = xgb.DMatrix(X_val, label=y_val)

    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'max_depth': XGB_PARAMS.get('max_depth', 5),
        'eta': XGB_PARAMS.get('learning_rate', 0.05),
        'subsample': XGB_PARAMS.get('subsample', 0.8),
        'colsample_bytree': XGB_PARAMS.get('colsample_bytree', 0.8),
        'lambda': XGB_PARAMS.get('reg_lambda', 1.0),
        'alpha':  XGB_PARAMS.get('reg_alpha', 0.0),
        'seed':   SEED,
    }

    num_boost_round = XGB_PARAMS.get('n_estimators', 800)

    try:
        bst = xgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            evals=[(dval, 'eval')],
            early_stopping_rounds=EARLY_STOP_ROUNDS,
            verbose_eval=False
        )
    except TypeError:
        # fallback se sua lib não aceitar early_stopping_rounds aqui
        bst = xgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            evals=[(dval, 'eval')],
            verbose_eval=False
        )
    return bst

def print_dots(text='Carregando', count=0, max_dots=100, fill_char='.', extra=''):
    # barra simples de progresso no terminal
    if max_dots <= 0: max_dots = 1
    count = min(max(count, 0), max_dots)
    dots = fill_char * count + ' ' * (max_dots - count)
    sys.stdout.write(f'\r\t{text} {int(100*count/max_dots):3d}% {dots} {extra}')
    sys.stdout.flush()
    if count == max_dots:
        sys.stdout.write('\n')
        sys.stdout.flush()

def fc_modelo():
    return XGBRegressor(**XGB_PARAMS)

def timestamp():
    return datetime.now().strftime("%d_%m_%y-%H-%M")

# ===========================
# Funções auxiliares
# ===========================
def filtrar_colunas_existentes(df, cols):
    """Garante que só usamos colunas que realmente existem no DataFrame."""
    return [c for c in cols if c in df.columns]

def drop_high_corr_columns(df, thr=0.97):
    """Remove colunas altamente correlacionadas, mantendo a primeira de cada grupo."""
    if df.shape[1] <= 1:
        return df
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > thr)]
    return df.drop(columns=to_drop, errors='ignore')

#def avaliar_modelo(model, X, y, topk_frac=TOPK_FRAC):
def avaliar_modelo(X, y, topk_frac=TOPK_FRAC):
    """
    Valida com TimeSeriesSplit.
    Retorna: (rmse_medio, topk_mean_medio)
    - rmse_medio: erro médio de previsão (quanto menor, melhor)
    - topk_mean_medio: média do y verdadeiro nos Top-K% maiores previstos (quanto maior, melhor)
      (Útil para simular: operar só os melhores sinais previstos)
    """
    if len(X) < (N_SPLITS + 1):
        # muito poucos dados para dividir no tempo
        return np.inf, -np.inf

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    rmses = []
    topk_means = []

    X_np = X.values  # para speed
    y_np = np.asarray(y)

    for fold_idx, (tr_idx, te_idx) in enumerate(tscv.split(X_np)):
        X_tr, X_te = X_np[tr_idx], X_np[te_idx]
        y_tr, y_te = y_np[tr_idx], y_np[te_idx]

        # Split final de validação para early stopping dentro do treino (pequena parte do passado mais recente)
        n_tr = len(X_tr)
        if n_tr < MIN_TRAIN_SAMPLES:
            return np.inf, -np.inf
        val_cut = max(int(n_tr * (1 - VAL_FRAC)), n_tr - MIN_VAL_SAMPLES)
        if val_cut >= n_tr:
            val_cut = max(n_tr - MIN_VAL_SAMPLES, 1)
        X_tr2, X_val = X_tr[:val_cut], X_tr[val_cut:]
        y_tr2, y_val = y_tr[:val_cut], y_tr[val_cut:]

        bst = treinar_booster(X_tr2, y_tr2, X_val, y_val)
        y_pred = bst.predict(xgb.DMatrix(X_te))

        #y_pred = mdl.predict(X_te)
        rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
        rmses.append(rmse)

        # Top-K: pega as maiores previsões e mede a média do y verdadeiro nelas
        if len(y_pred) > 0:
            k = max(1, int(len(y_pred) * topk_frac))
            idx_sorted = np.argsort(y_pred)[::-1]  # do maior para o menor
            idx_topk = idx_sorted[:k]
            topk_mean = float(np.mean(y_te[idx_topk]))
        else:
            topk_mean = float('nan')
        topk_means.append(topk_mean)

    rmse_medio = float(np.mean(rmses)) if len(rmses) else np.inf
    topk_mean_medio = float(np.nanmean(topk_means)) if len(topk_means) else float('nan')
    return rmse_medio, topk_mean_medio

# ===========================
# Carregamento dos dados
# ===========================
with open("trades.json", "r") as f:
    raw = json.load(f)

entradas = [x["entrada"] for x in raw["data"]]
variacoes = [x["porcentagemVariacao"] for x in raw["data"]]

X_full = pd.DataFrame(entradas)
# y bruto como Series (mantém índice)
y_raw = pd.Series(variacoes, index=X_full.index, dtype=float)

if USE_ATR_TARGET and ATR_COL in X_full.columns:
    atr_ser = X_full[ATR_COL].astype(float).shift(ATR_SHIFT_DECISAO)
    mask_valid = atr_ser.notna()
    X_full = X_full.loc[mask_valid].copy()
    y_raw  = y_raw.loc[mask_valid]
    atr_ser = atr_ser.loc[mask_valid]
    y = (y_raw / atr_ser.clip(lower=EPS_VOL)).astype(float)
else:
    y = y_raw.copy()

# Remove colunas 100% nulas
X_full.dropna(axis=1, how="all", inplace=True)

# ===========================
# Lista de indicadores (mantive as suas)
# ===========================
core = []

target_indicadores = [
    # 'rsi','rsi3c','rsi5c','rsi7c',
    'adx','adx3c','adx5c','adx7c',
    # 'atr','atr3c',
    # 'vwap3c','vwap5c','vwap7c',
    # 'force15mBtc','force5m20'
]
target_indicadores = [
    'rsi','rsi3c','rsi5c','rsi7c',
    'adx','adx3c','adx5c','adx7c',
    'atr','atr3c','atr5c',
    'roc','roc3c','roc5c','roc7c',
    'vwap','vwap3c','vwap5c','vwap7c',
    'volume','volume3c','volume5c','volume7c',
    'obv','obv3c','obv5c','obv7c',
    'pb','pb3c','pb5c','pb7c',
    'bandwidth','bandwidth3c','bandwidth5c','bandwidth7c',
    'macd','macd3c','macd5c','macd7c',
    'histograma','histograma3c','histograma5c','histograma7c',
    'signal','signal3c','signal5c','signal7c',
    'mfi','mfi3c','mfi5c','mfi7c',
    'estocasticoK','estocasticoK3c','estocasticoK5c','estocasticoK7c',
    'estocasticoD','estocasticoD3c','estocasticoD5c','estocasticoD7c',
    'adx30mBtc',
    'force5m20','force15m20','force30m20',
    'force5m9','force15m9','force30m9',
    'force5mBtc','force15mBtc','force30mBtc',
    'force5m9Btc','force15m9Btc','force30m9Btc'
]
indice = target_indicadores.copy()

# Mantemos apenas os indicadores que de fato existem no X_full, para evitar prints excessivos
colunas_existentes = filtrar_colunas_existentes(X_full, indice)
if len(colunas_existentes) == 0:
    print("⚠️ Nenhuma das colunas desejadas existe no DataFrame de entrada.")
    sys.exit(0)

resultados = []
melhor_rmse_global = float('inf')
melhor_core_global = []
melhor_topk_global = float('-inf')
melhor_score_global = float('inf')

print("\n" + "🔺"*30)
print("🚀 INICIANDO OS TESTES DE SELEÇÃO DE INDICADORES")
print("🔻"*30 + "")
print(f"\n🕐 {datetime.now().strftime('%d/%m/%Y %H:%M')}")
print(f"ℹ️  Total de colunas disponíveis: {len(X_full.columns)} | Indicadores-alvo existentes: {len(colunas_existentes)}")

# ===========================
# Loop principal
# ===========================
for count, item in enumerate(colunas_existentes, start=1):
    # Evita repetir o mesmo "core_inicial"
    if any(item == r["core_inicial"] for r in resultados):
        print(f"\n⏭️  Rodada {count}/{len(colunas_existentes)} — '{item}' já avaliado antes. Pulando...")
        continue

    core = [item]
    core_seed = core[0]  # <- indicador inicial (semente), não será removido
    candidatos = [c for c in colunas_existentes if c != item]

    print(f'\n\n🟢 Rodada {count}/{len(colunas_existentes)} — Core inicial: {core[0]}')
    colunas_validas_core = filtrar_colunas_existentes(X_full, core)
    X_core = X_full[colunas_validas_core].dropna()
    if USAR_FILTRO_CORR:
        X_core = drop_high_corr_columns(X_core, thr=CORR_THR)
    y_core = y.loc[X_core.index]

    if len(X_core) < (N_SPLITS + 1):
        print("⛔ Poucos dados após remoção de NaNs. Pulando este core.")
        continue

    modelo_base = fc_modelo()
    melhor_rmse, melhor_topk = avaliar_modelo(X_core, y_core)
    melhor_score = calc_score(melhor_rmse, melhor_topk)
    print(f'🔧 RMSE: {melhor_rmse:.4f} | TopK({int(TOPK_FRAC*100)}%): {melhor_topk:.4f} | Score: {melhor_score:.6f} ({SELECT_BY})')
    # dentro do loop, quando atualiza “best”:
    if is_better(melhor_score, melhor_score_global):
        melhor_score_global = melhor_score
        melhor_core_global  = core.copy()
        melhor_rmse_global  = melhor_rmse
        melhor_topk_global  = melhor_topk
    # Controle de parada por estagnação
    sem_melhora = 0
    rodadas = 0
    melhorou_alguma = True

    while TESTE_COM_INDICADORES and len(candidatos) > 0 and rodadas < MAX_RODADAS:
        rodadas += 1
        print(f"\n\t🟡 Buscando melhor indicador extra (tentativa {rodadas})")
        melhorias = []
        total_cands = len(candidatos)
        for i, indicador in enumerate(candidatos, start=1):
            if indicador not in X_full.columns:
                continue

            colunas_teste = core + [indicador]
            colunas_teste = filtrar_colunas_existentes(X_full, colunas_teste)
            X_teste = X_full[colunas_teste].dropna()
            if USAR_FILTRO_CORR:
                X_teste = drop_high_corr_columns(X_teste, thr=CORR_THR)
            y_teste = y.loc[X_teste.index]

            if len(X_teste) < (N_SPLITS + 1):
                extra = f"(poucos dados)"
                print_dots('▶️ ', count=i, max_dots=total_cands, extra=extra)
                continue

            modelo = fc_modelo()
            rmse, topk_mean = avaliar_modelo(X_teste, y_teste)
            #score = calc_score(rmse, topk_mean)
            melhorias.append((indicador, rmse, topk_mean))

            extra = f" {indicador} → RMSE={rmse:.4f} | TopK={topk_mean:.4f} | Score: {melhor_score:.6f}"
            print_dots('▶️ ', count=i, max_dots=total_cands, extra=extra)

        if not melhorias:
            print("\n\t\t🟠 Nenhuma melhoria possível com os candidatos restantes.")
            break

        # Ordena por RMSE (menor é melhor)
        melhorias.sort(key=chave)
        melhor_indicador, novo_rmse, novo_topk = melhorias[0]
        novo_score = calc_score(novo_rmse, novo_topk)

        if is_better(novo_score, melhor_score):
            core.append(melhor_indicador)
            candidatos.remove(melhor_indicador)
            melhor_rmse, melhor_topk, melhor_score = novo_rmse, novo_topk, novo_score
            print(f"\n\t☑️  Adicionado: {melhor_indicador} | RMSE: {melhor_rmse:.4f} | TopK: {melhor_topk:.4f} | Score: {melhor_score:.6f}")

            # ♻️ Reciclagem do core: tenta remover algum antigo que esteja atrapalhando
            
            if len(core) >= MIN_CORE_FOR_RECYCLE:
                last_added = melhor_indicador
                houve_melhora = True
                while houve_melhora:
                    houve_melhora = False
                    for ind in list(core):
                        if ind == last_added:
                            continue  # não remove o recém-adicionado nesta passada
                        if FIXAR_SEMENTE_NO_CORE and ind == core_seed:
                            continue  # nunca remover a semente

                        core_teste = [c for c in core if c != ind]

                        # garantia extra: semente sempre presente
                        if FIXAR_SEMENTE_NO_CORE and core_seed not in core_teste:
                            continue

                        colunas_validas = filtrar_colunas_existentes(X_full, core_teste)
                        X_teste = X_full[colunas_validas].dropna()
                        if USAR_FILTRO_CORR:
                            X_teste = drop_high_corr_columns(X_teste, thr=CORR_THR)
                        y_teste = y.loc[X_teste.index]
                        if len(X_teste) < (N_SPLITS + 1):
                            continue

                        rmse_teste, topk_teste = avaliar_modelo(X_teste, y_teste)  # reciclagem
                        score_teste = calc_score(rmse_teste, topk_teste)
                        if is_better(score_teste, melhor_score):
                            print(f'\t\t♻️  Removido: {ind} → RMSE: {rmse_teste:.4f} | TopK: {topk_teste:.4f} | Score: {score_teste:.6f} (↑)')
                            core = core_teste
                            melhor_rmse, melhor_topk, melhor_score = rmse_teste, topk_teste, score_teste
                            if ind not in candidatos:
                                candidatos.append(ind)
                            houve_melhora = True
                            break

            # Fim reciclagem

        else:
            sem_melhora += 1
            print(f"\n\t\t🟠 Sem melhora. Score novo={novo_score:.6f} vs melhor={melhor_score:.6f}  (sem_melhora={sem_melhora}/{PACIENCIA})")
            if sem_melhora >= PACIENCIA:
                print("\t⛳ Parando por estagnação.")
                break

    # Final desta semente (core inicial)
    resultado_dict = {
        "core_inicial": item,
        "rmse_final": melhor_rmse,
        "topk_final": melhor_topk,
        "score_final": melhor_score,     # ⭐ sempre com o critério escolhido
        "criterio": SELECT_BY,           # ⭐ guarda o modo usado
        "core_final": core.copy()
    }
    resultados.append(resultado_dict)
    print("\n\t🔴 Processo finalizado.")
    print(f"\t⚙️  Core final: {core}")
    print(f"\t🏁 RMSE final: {melhor_rmse:.4f} | TopK final: {melhor_topk:.4f} | Score: {melhor_score:.6f} ({SELECT_BY})")

    if melhor_rmse < melhor_rmse_global:
        melhor_rmse_global = melhor_rmse
        melhor_core_global = core.copy()
        melhor_topk_global = melhor_topk

# ===========================
# Salvamento dos resultados
# ===========================
os.makedirs("relatorios", exist_ok=True)
file_path = f"relatorios/corefinder_{timestamp()}.csv"
#df_res = pd.DataFrame(resultados).sort_values(by="rmse_final", ascending=True)
df_res = pd.DataFrame(resultados).copy()

# garante score_final
if 'score_final' not in df_res.columns:
    df_res['score_final'] = df_res.apply(
        lambda r: calc_score(r['rmse_final'], r['topk_final']),
        axis=1
    )

if SELECT_BY == 'rmse':
    sort_col, asc = 'rmse_final', True
elif SELECT_BY == 'topk':
    sort_col, asc = 'topk_final', False
else:
    sort_col, asc = 'score_final', True

df_res = df_res.sort_values(by=sort_col, ascending=asc)

# Adiciona uma linha "final" com o melhor conjunto geral
linha_final = pd.DataFrame([{
    "tipo": "final",
    "criterio": SELECT_BY,
    "core_inicial_best": df_res.iloc[0]["core_inicial"] if len(df_res) else None,  # opcional
    "rmse_final_best": melhor_rmse_global if np.isfinite(melhor_rmse_global) else None,
    "topk_final_best": melhor_topk_global if np.isfinite(melhor_rmse_global) else None,
    "score_final_best": melhor_score_global if np.isfinite(melhor_score_global) else None,
    "core_final_best": melhor_core_global,
    "gerado_em": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
}])

df_out = pd.concat([df_res, linha_final], ignore_index=True)
df_out.to_csv(file_path, index=False)
print(f"\n🕐 {datetime.now().strftime('%d/%m/%Y %H:%M')}")
print(f"\n📄 Resultados salvos em: {file_path}")
