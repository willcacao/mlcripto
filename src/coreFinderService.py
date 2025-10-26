# xgb4-corefinder_profile_trading-r1.py
# Perfil "trading" + correções de robustez:
# - SELECT_BY="score", W_TOPK=1.0, TOPK_FRAC=0.20, USE_ATR_TARGET=True
# - Clipping do alvo normalizado por ATR (ex.: ±3 ATRs)
# - Reponderação de amostras por |y_norm| (opcional)
# - Splits temporais com fallback e embargo
# - Treino robusto quando não há conjunto de validação na dobra
# - Top-K no teste final medido no retorno BRUTO (com custos)
# - Flag USE_ATR_THIS_RUN para não exigir ATR quando a coluna não existir
# - Pesos também no treino final p/ consistência
# - Ordenação estável no CSV

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
import xgboost as xgb
from sklearn.metrics import mean_squared_error
from sklearn.metrics import roc_auc_score, log_loss

import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
np.random.seed(42)

# ===========================
# Configurações gerais
# ===========================

# === novo ===
MODO = "cls"  # "reg" (regressão) | "cls" (classificação)

TEST_ALL_TOGETHER = True    # True: testa todas features juntas | False: feature selection automático
N_SPLITS = 6                 # validação no tempo (4–6 costuma ser bom)
SEED = 42
TESTE_COM_INDICADORES = True
EARLY_STOP_ROUNDS = 140
TOPK_FRAC = 0.20             # fração de sinais usada no Top-K (perfil trading)
MAX_RODADAS = 100
PACIENCIA = 2                # rodadas sem melhora antes de parar
USAR_FILTRO_CORR = False     # Eliminar colunas muito parecidas no subset
CORR_THR = 0.97

# Reciclagem
MIN_CORE_FOR_RECYCLE = 4     # só recicla quando o core tiver pelo menos 4
FIXAR_SEMENTE_NO_CORE = True

# Salvamento de modelos
SALVAR_N_MODELOS = 0         # número de melhores modelos para salvar (0 = salvar todos)

# Validação interna no treino
VAL_FRAC = 0.15
MIN_VAL_SAMPLES = 50
MIN_TRAIN_SAMPLES = 20
TRAIN_FRAC = 0.70            # fração para treino (padronizar com treino final)

SAVE = True # True para salvar modelos

# Critério de seleção — perfil trading
SELECT_BY = "rmse"          # "rmse" | "topk" | "score"
W_TOPK = 1.0                 # peso do Top-K no score híbrido
EPS_IMPROVE = 1e-6
LAMBDA_COMPLEX = 0.003       # penalização leve por complexidade do core
assert SELECT_BY in {"rmse", "topk", "score"}

# Alvo por ATR
USE_ATR_TARGET = True
ATR_COL = 'atr1c'              # coluna com ATR normalizado (ex.: ATR/close)
ATR_SHIFT_DECISAO = 0        # 0: decisão no close(t) usa ATR(t); se decidir no open(t): 1
EPS_VOL = 1e-8
EVAL_TOPK_ON_RAW = True      # mede Top-K no retorno bruto (mais alinhado com P&L)
TARGET = 'variacao' # 'variacao' | 'lucro'

# Custos e embargo
EMBARGO = 1                  # gap mínimo entre treino e teste para evitar contágio temporal
FEE_BPS = 7                  # 0.07% por trade
SLIP_BPS = 5                 # 0.05% estimativa de slippage
NET_BPS = (FEE_BPS + SLIP_BPS) / 1e4

# Clipping do alvo
CLIP_TARGET = True           # liga/desliga clipping do y normalizado
CLIP_ATR = 3.0               # corta y_norm em ±3 ATRs (ajuste fino se quiser)

# Pesos por amostra (|y_norm| e, opcionalmente, recência)
USE_SAMPLE_WEIGHTS = True
ALPHA_WEIGHT = 0.5           # força do peso por |y_norm|
WEIGHT_CAP = 3.0             # limite de |y_norm| para cálculo de peso (em ATRs)
USE_RECENCY_DECAY = False    # opcional: peso maior para dados mais recentes
RECENCY_STRENGTH = 0.0       # 0.0 = sem efeito; ex.: 0.5, 1.0…

# Balanceamento positivo vs negativo na regressão (similar ao scale_pos_weight)
USE_POS_NEG_BALANCE = False   # ativar balanceamento de positivos vs negativos


# alvo de sucesso para classificação
USE_SUCCESS_RAW = True      # True: usa retorno bruto líquido, False: usa ATR
THRESHOLD_RAW = 0.0         # sucesso se (y_raw - NET_BPS) >= THRESHOLD_RAW
THRESHOLD_ATR = 0.5         # sucesso se y_norm >= THRESHOLD_ATR (se USE_SUCCESS_RAW=False)

# Parâmetros do booster XGBoost (via xgb.train)
XGB_PARAMS = {
    'objective': 'reg:squarederror',
    'eval_metric': 'rmse',
    'max_depth': 4,           # 4–6 //era 5
    'eta': 0.05,              # 0.03–0.10
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'lambda': 1.0,
    'alpha': 0.0,
    'seed': SEED,
}
NUM_BOOST_ROUND = 400        # 400–1200

# === novo ===
XGB_CLS_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": ["auc", "logloss"], # era ["auc", "logloss"] testar ["auc"] quando estiver 100%
    "max_depth": 3, # era 5 // testar 2 quando estiver 100%
    "min_child_weight": 2.5, # era 1 testar 2 quando estiver 100%
    "learning_rate": 0.015, # 
    # "gamma": 0.05, # 
    "eta": 0.05,
    "subsample": 0.65,
    "colsample_bytree": 0.70,
    "lambda": 0.5,
    "alpha": 0.0,
    "seed": SEED,
    "scale_pos_weight": 1,  # ajuste se houver forte desbalanceamento (neg/pos)
}

NUM_BOOST_ROUND_CLS = 400
# ===========================
# Utilidades
# ==========================
def timestamp():
    return datetime.now().strftime("%d_%m_%y-%H-%M")

def print_dots(text='Carregando', count=0, max_dots=100, fill_char='.', extra=''):
    if max_dots <= 0: max_dots = 1
    count = min(max(count, 0), max_dots)
    dots = fill_char * count + ' ' * (max_dots - count)
    sys.stdout.write(f'\r\t{text} {int(100*count/max_dots):3d}% {dots} {extra}')
    sys.stdout.flush()
    if count == max_dots:
        sys.stdout.write('\n'); sys.stdout.flush()

# Chaves e score
def chave(m):
    _, rmse, topk = m
    if SELECT_BY == "rmse":
        return (rmse, )
    if SELECT_BY == "topk":
        return (-topk, )
    return (rmse - W_TOPK * topk, )  # híbrido

def calc_score(rmse_or_negauc, topk, core_size=None):
    if MODO == "reg":
        # como já estava
        base = rmse_or_negauc if SELECT_BY == "rmse" else (rmse_or_negauc - W_TOPK * topk if SELECT_BY=="score" else -topk)
    else:
        # rmse_or_negauc aqui é -AUC; topk = topk_precision
        if SELECT_BY == "rmse":   # não faz sentido para cls, mas mantemos compat
            base = rmse_or_negauc
        elif SELECT_BY == "topk":
            base = -topk  # queremos topk_precision alta
        else:
            # híbrido: minimizar => combinar (-AUC) e (-topk_precision)
            base = rmse_or_negauc - W_TOPK * topk
    return base + (LAMBDA_COMPLEX * core_size if core_size is not None else 0.0)

def is_better(new_score, best_score, eps=EPS_IMPROVE):
    return new_score < (best_score - eps)

# Pesos por amostra (|y_norm| e, opcionalmente, recência)
def make_weights(y_train_norm, balance_pos_neg=True):
    if not USE_SAMPLE_WEIGHTS:
        return None
    
    # Peso baseado na magnitude
    y_abs = np.abs(y_train_norm)
    w_mag = 1.0 + ALPHA_WEIGHT * np.minimum(y_abs, WEIGHT_CAP)
    
    # Balanceamento positivo vs negativo (similar ao scale_pos_weight)
    if balance_pos_neg and MODO == "reg" and USE_POS_NEG_BALANCE:
        n_pos = np.sum(y_train_norm > 0)
        n_neg = np.sum(y_train_norm < 0)
        if n_pos > 0 and n_neg > 0:
            # Peso maior para positivos (raros mas valiosos)
            balance_ratio = n_neg / n_pos
            w_balance = np.where(y_train_norm > 0, balance_ratio, 1.0)
            w_mag = w_mag * w_balance
    
    if USE_RECENCY_DECAY and RECENCY_STRENGTH > 0.0:
        n = len(y_train_norm)
        t = np.linspace(0.0, 1.0, n)  # 0=antigo, 1=recente
        w_rec = np.exp(RECENCY_STRENGTH * (t - 1.0))  # recente ≈ 1.0
        return w_mag * w_rec
    return w_mag

# Treino do booster com early stopping (aceita ausência de validação)
def treinar_booster(X_tr2, y_tr2, X_val=None, y_val=None, w_tr2=None, w_val=None):
    # escolhe params conforme MODO
    params = XGB_PARAMS if MODO == "reg" else {
        **XGB_CLS_PARAMS,
        # recalcula seed se mudou
        "seed": XGB_PARAMS.get("seed", SEED)
    }
    num_rounds = NUM_BOOST_ROUND if MODO == "reg" else NUM_BOOST_ROUND_CLS

    dtrain = xgb.DMatrix(X_tr2, label=y_tr2, weight=w_tr2)
    if X_val is None or y_val is None or len(X_val) == 0:
        return xgb.train(params, dtrain, num_boost_round=num_rounds, verbose_eval=False)

    dval = xgb.DMatrix(X_val, label=y_val, weight=w_val)
    try:
        return xgb.train(
            params, dtrain, num_boost_round=num_rounds,
            evals=[(dval, 'eval')], early_stopping_rounds=EARLY_STOP_ROUNDS, verbose_eval=False
        )
    except TypeError:
        return xgb.train(params, dtrain, num_boost_round=num_rounds, evals=[(dval, 'eval')], verbose_eval=False)

# Filtro de colunas realmente existentes
def filtrar_colunas_existentes(df, cols):
    return [c for c in cols if c in df.columns]

# (opcional) Remover colunas muito correlacionadas no subset
def drop_high_corr_columns(df, thr=0.97):
    if df.shape[1] <= 1:
        return df
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > thr)]
    return df.drop(columns=to_drop, errors='ignore')

# Split temporal com embargo (robusto para séries curtas)
def purged_time_splits(n, n_splits):
    if n_splits <= 0:
        return
    fold_size = n // (n_splits + 1)
    if fold_size <= 0:
        # Fallback: 1 dobra no terço final
        test_start = max(1, int(n * 0.66))
        train_end = max(0, test_start - EMBARGO)
        if train_end > 0 and test_start < n:
            yield (list(range(0, train_end)), list(range(test_start, n)))
        return
    for i in range(1, n_splits + 1):
        test_start = fold_size * i
        test_end = min(test_start + fold_size, n)
        train_end = max(0, test_start - EMBARGO)
        if train_end <= 0 or test_start >= test_end:
            continue
        yield (list(range(0, train_end)), list(range(test_start, test_end)))

# Avaliação com validação temporal — passa weights por dobra
def avaliar_modelo(X, y, topk_frac=TOPK_FRAC, y_topk=None):
    if len(X) < (N_SPLITS + 1):
        return np.inf, -np.inf

    rmses, topk_means = [], []

    X_np = X.values
    y_np = np.asarray(y)
    y_topk_np = y_np if y_topk is None else np.asarray(y_topk)

    n = len(X_np)
    any_fold = False
    for tr_idx, te_idx in purged_time_splits(n, N_SPLITS):
        any_fold = True
        X_tr, X_te = X_np[tr_idx], X_np[te_idx]
        y_tr, y_te = y_np[tr_idx], y_np[te_idx]
        y_te_topk = y_topk_np[te_idx]

        n_tr = len(X_tr)
        if n_tr < MIN_TRAIN_SAMPLES:
            return np.inf, -np.inf

        # Ajustar para usar 70% do total para treino (padronizar com treino final)
        total_samples = len(X_np)
        train_cut = max(int(total_samples * TRAIN_FRAC), MIN_TRAIN_SAMPLES)
        val_cut = max(int(total_samples * (TRAIN_FRAC + VAL_FRAC)), train_cut + MIN_VAL_SAMPLES)

        # Garantir que não exceda os dados disponíveis DENTRO do bloco de treino
        # (validação precisa existir dentro de X_tr)
        if val_cut > len(X_tr):
            val_cut = len(X_tr)
        if train_cut > val_cut:
            train_cut = max(val_cut - MIN_VAL_SAMPLES, MIN_TRAIN_SAMPLES)

        X_tr2, X_val = X_tr[:train_cut], X_tr[train_cut:val_cut]
        y_tr2, y_val = y_tr[:train_cut], y_tr[train_cut:val_cut]

        # Fallback caso não haja validação
        if len(X_val) == 0:
            X_val = None
            y_val = None

        # pesos por dobra (apenas no treino/validação)
        w_fold = make_weights(y_tr)
        if w_fold is not None and X_val is not None:
            w_tr2 = w_fold[:train_cut]
            w_val = w_fold[train_cut:val_cut]
        elif w_fold is not None:
            w_tr2, w_val = w_fold[:train_cut], None
        else:
            w_tr2 = w_val = None

        bst = treinar_booster(X_tr2, y_tr2, X_val, y_val, w_tr2=w_tr2, w_val=w_val)
        y_pred = bst.predict(xgb.DMatrix(X_te))

        rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
        rmses.append(rmse)

        if len(y_pred) > 0:
            k = max(1, int(len(y_pred) * topk_frac))
            idx_sorted = np.argsort(y_pred)[::-1]
            idx_topk = idx_sorted[:k]
            gross = float(np.mean(y_te_topk[idx_topk]))
            topk_mean = float(gross - NET_BPS)
        else:
            topk_mean = float('nan')
        topk_means.append(topk_mean)

    if not any_fold:
        return np.inf, -np.inf

    return float(np.mean(rmses)), float(np.nanmean(topk_means))

def avaliar_modelo_cls(X, y_bin, topk_frac=TOPK_FRAC):
    # retorna: (neg_auc_para_score, topk_precision)
    if len(X) < (N_SPLITS + 1):
        return np.inf, -np.inf

    aucs, topk_precs = [], []
    X_np = X.values
    y_np = np.asarray(y_bin).astype(int)

    n = len(X_np)
    any_fold = False
    for tr_idx, te_idx in purged_time_splits(n, N_SPLITS):
        any_fold = True
        X_tr, X_te = X_np[tr_idx], X_np[te_idx]
        y_tr, y_te = y_np[tr_idx], y_np[te_idx]

        # cortes de treino/val como na regressão
        total_samples = len(X_np)
        train_cut = max(int(total_samples * TRAIN_FRAC), MIN_TRAIN_SAMPLES)
        val_cut = max(int(total_samples * (TRAIN_FRAC + VAL_FRAC)), train_cut + MIN_VAL_SAMPLES)
        if val_cut > len(X_tr):
            val_cut = len(X_tr)
        if train_cut > val_cut:
            train_cut = max(val_cut - MIN_VAL_SAMPLES, MIN_TRAIN_SAMPLES)

        X_tr2, X_val = X_tr[:train_cut], X_tr[train_cut:val_cut]
        y_tr2, y_val = y_tr[:train_cut], y_tr[train_cut:val_cut]
        if len(X_val) == 0:
            X_val = None
            y_val = None

        bst = treinar_booster(X_tr2, y_tr2, X_val, y_val)
        p_te = bst.predict(xgb.DMatrix(X_te))  # probabilidades

        # AUC
        if len(np.unique(y_te)) > 1:
            auc = float(roc_auc_score(y_te, p_te))
        else:
            auc = np.nan  # dobra degenerada
        aucs.append(auc)

        # TopK-precision
        if len(p_te) > 0:
            k = max(1, int(len(p_te) * topk_frac))
            idx_sorted = np.argsort(p_te)[::-1][:k]
            topk_prec = float(np.mean(y_te[idx_sorted]))  # proporção de 1s no TopK
        else:
            topk_prec = float('nan')
        topk_precs.append(topk_prec)

    if not any_fold:
        return np.inf, -np.inf

    # Para compatibilidade com seu "score que minimiza", usamos -AUC (quanto menor melhor → AUC maior)
    neg_auc = float(-np.nanmean(aucs))
    topk_precision = float(np.nanmean(topk_precs))
    return neg_auc, topk_precision
# ===========================
# Indicadores a testar
# ===========================

target_indicadores2 = [
    'rsi1c','rsi3c','rsi6c',
    # 'adx1c',
    'adx3c',
    # 'adx6c',
    'atr1c','atr3c','atr6c',
    'roc1c',
    # 'roc3c',
    'roc6c',
    'vwap1c','vwap3c','vwap6c',
    # 'volume1c',
    # 'volume3c',
    # 'volume6c',
    # 'obv1c',
    'obv3c',
    # 'obv6c',
    # 'pb1c',
    'pb3c','pb6c',
    'bandwidth1c',
    # 'bandwidth3c',
    'bandwidth6c',
    'macd1c','macd3c','macd6c',
    # 'histograma1c',
    'histograma3c','histograma6c',
    'signal1c',
    # 'signal3c',
    # 'signal6c',
    'mfi1c','mfi3c','mfi6c',
    'estocasticoK1c','estocasticoK3c',
    # 'estocasticoK6c',
    'estocasticoD1c','estocasticoD3c','estocasticoD6c',
    'adx30mBtc',
    'adx15mBtc',
    'force5m20',
    'force15m20',
    'force30m20',
    'force5m9',
    'force15m9',
    'force30m9',
    'force5mBtc',
    'force15mBtc',
    'force30mBtc',
    'force5m9Btc',
    'force15m9Btc',
    'force30m9Btc',
    # 'emAlta5m',
    # 'emAlta15m',
    # 'emAlta30m',
    # 'emAlta5mBtc',
    # 'emAlta15mBtc',
    # 'emAlta30mBtc',
    'mm20',
    'mm50',
    # 'lat10',
    # 'lat15',
    # 'lat20',
    # 'lat10BTC',
    # 'lat15BTC',
    # 'lat20BTC'
]

target_indicadores2 = [
    "mm20", "mm50",
    "pb1c", "pb3c", "pb6c",
    # "type",
    "adx1c", "adx3c", "adx6c",
    "atr1c", "atr3c", "atr6c",
    "lat10", "lat15", "lat20",
    "mfi1c", "mfi3c", "mfi6c",
    "obv1c", "obv3c", "obv6c",
    "roc1c", "roc3c", "roc6c",
    "rsi1c", "rsi3c", "rsi6c",
    # "btc_up",
    "emAlta",
    "macd1c", "macd3c", "macd6c",
    "vwap1c", "vwap3c", "vwap6c",
    "div_obv", "roc_snr",
    # "emAlta5m",
    "emAlta15m", "emAlta30m",
    "force5m9", "force15m9", "force30m9",
    "force5m20", "force15m20", "force30m20",
    "force5mBtc", "force15mBtc", "force30mBtc",
    "lat10BTC", "lat15BTC", "lat20BTC",
    "signal1c", "signal3c", "signal6c",
    "volume1c", "volume3c", "volume6c",
    "emAltaBtc",
    # "emAlta5mBtc",
    "emAlta15mBtc", "emAlta30mBtc",
    "force5m9Btc", "force15m9Btc", "force30m9Btc",
    "adxBtc30m1c", "adxBtc30m3c", "adxBtc30m6c",
    "adxBtc30m_di1c", "adxBtc30m_di3c", "adxBtc30m_di6c",
    "bandwidth1c", "bandwidth3c", "bandwidth6c",
    "histograma1c", "histograma3c", "histograma6c",
    "hist_cross_up", 
    # "hist_cross_down",
    # "macd_cross_up",
    # "macd_cross_down",
    "k_cross_up", "k_cross_down",
    "k_oversold", "k_overbought",
    "estocasticoD1c", "estocasticoD3c", "estocasticoD6c",
    "estocasticoK1c", "estocasticoK3c", "estocasticoK6c",
    "mfi_oversold", "mfi_overbought",
    "pb_peso_adx", "pb_up_alinhado",
    "roc_peso_btc", "roc_up_alinhado", "roc_up_reforcado",
    "divergencia_obv", "squeeze_setup", "squeeze_alinhado_btc",
    "breakout_vol", "breakout_pb_vol",
    # "breakout_thrust",
    "btc_vies_acelera",
    "impulso_peso_adx", "impulso_com_alinhamento",
    "rsi_dist_peso_adx",
    # "gatilho_kd_oversold", 
    "gatilho_kd_overbought",
    "reversao_vwap_bw", "reversao_com_silencio",
    "compra_sobre_vwap", 
    # "venda_sob_vwap",
    # "timestamp"
    ]

target_indicadores = [
    # ===== TOP 10 INDICADORES MAIS IMPORTANTES =====
    'btc_vies_acelera',    # 1º - Viés de aceleração do BTC (0.0285)
    'mm50_1c',             # 2º - Média móvel 50 períodos, 1 candle (0.0270)
    'atr1c',               # 3º - Average True Range, 1 candle (0.0185)
    'force30m9',           # 4º - Force Index 30min, parâmetro 9 (0.0171)
    # 'emAlta15mBtc',        # 5º - Em alta 15min BTC (0.0169)
    'volume1c',            # 6º - Volume, 1 candle (0.0166)
    'emAltaBtc',           # 7º - Em alta BTC (0.0144)
    'force15mBtc',         # 8º - Force Index 15min BTC (0.0144)
    'force5m9Btc',         # 9º - Force Index 5min, parâmetro 9, BTC (0.0137)
    # 'lat10BTC',            # 10º - Lateralização 10 períodos BTC (0.0136)

    # ===== PRÓXIMOS 20 INDICADORES (11º ao 30º) =====
    'force30m9Btc',        # 11º - Force Index 30min, parâmetro 9, BTC (0.0132)
    'emAlta',              # 12º - Em alta (0.0132)
    'adxBtc30m_di3c',      # 13º - ADX BTC 30min, DI 3 candles (0.0130)
    'force5mBtc',          # 14º - Force Index 5min BTC (0.0129)
    'force15m20',          # 15º - Force Index 15min, parâmetro 20 (0.0128)
    # 'adxBtc30m_di1c',      # 16º - ADX BTC 30min, DI 1 candle (0.0127)
    'mm20_1cBtc',          # 17º - Média móvel 20 períodos, 1 candle, BTC (0.0126)
    'adxBtc30m3c',         # 18º - ADX BTC 30min, 3 candles (0.0126)
    'force15m9Btc',        # 19º - Force Index 15min, parâmetro 9, BTC (0.0124)
    'force30mBtc',         # 20º - Force Index 30min BTC (0.0124)
    'signal1c',            # 21º - Sinal MACD, 1 candle (0.0122)
    'macd1c',              # 22º - MACD, 1 candle (0.0121)
    # 'adxBtc30m6c',         # 23º - ADX BTC 30min, 6 candles (0.0119)
    'force15m9',           # 24º - Force Index 15min, parâmetro 9 (0.0116)
    'mm9_1c',              # 25º - Média móvel 9 períodos, 1 candle (0.0116)
    'adxBtc30m_di6c',      # 26º - ADX BTC 30min, DI 6 candles (0.0115)
    # 'lat15BTC',            # 27º - Lateralização 15 períodos BTC (0.0115)
    'pb1c',                # 28º - Percent B (Bollinger), 1 candle (0.0114)
    'mm20_3c',             # 29º - Média móvel 20 períodos, 3 candles (0.0111)
    'volume6c',            # 30º - Volume, 6 candles (0.0110)

    # ===== PRÓXIMOS 20 INDICADORES (31º ao 50º) =====
    'adxBtc30m1c',         # 31º - ADX BTC 30min, 1 candle (0.0107)
    # 'lat20BTC',            # 32º - Lateralização 20 períodos BTC (0.0106)
    'rsi1c',               # 33º - RSI, 1 candle (0.0105)
    'atr6c',               # 34º - Average True Range, 6 candles (0.0103)
    'atr3c',               # 35º - Average True Range, 3 candles (0.0102)
    # 'emAltaCount',         # 36º - Contador em alta (0.0101)
    'vwap3c',              # 37º - VWAP, 3 candles (0.0101)
    'rsi_dist_peso_adx',   # 38º - RSI distância peso ADX (0.0101)
    'pb_peso_adx',         # 39º - Percent B peso ADX (0.0101)
    # 'macd6c',              # 40º - MACD, 6 candles (0.0100)
    # 'mm50_3c',             # 41º - Média móvel 50 períodos, 3 candles (0.0097)
    'mm20_1c',             # 42º - Média móvel 20 períodos, 1 candle (0.0097)
    'signal3c',            # 43º - Sinal MACD, 3 candles (0.0096)
    'pb3c',                # 44º - Percent B (Bollinger), 3 candles (0.0096)
    'force30m20',          # 45º - Force Index 30min, parâmetro 20 (0.0093)
    'bandwidth3c',         # 46º - Bandwidth Bollinger, 3 candles (0.0093)
    'impulso_peso_adx',    # 47º - Impulso peso ADX (0.0092)
    'vwap6c',              # 48º - VWAP, 6 candles (0.0091)
    # 'lat20',               # 49º - Lateralização 20 períodos (0.0090)
    'histograma1c',        # 50º - Histograma MACD, 1 candle (0.0090)

    # ===== RESTANTE DOS INDICADORES (51º ao 103º) - IMPORTÂNCIA MENOR =====
    'bandwidth1c',
    'estocasticoD1c',
    'histograma6c',
    'signal6c',
    'estocasticoK6c',
    # 'mm9_3c',
    # 'roc_peso_btc', 
    'force5m9',
    # 'mm50_6c', 'emAlta30mBtc', 'bandwidth6c',
    'rsi6c',
    'roc3c', 
    'force5m20',
    # 'macd3c', 'adx6c', 'lat15', 'mfi6c',
    'estocasticoK1c',
    'vwap1c',
    'roc1c', 
    'mm20_6c',
    'pb6c',
    # 'histograma3c', 'obv6c', 'roc_up_reforcado',
    'mm9_6c', 
    # 'roc6c', 
    'btc_up',
    'rsi3c', 
    'adx1c',
    # 'adx3c', 'k_oversold', 
    # 'divergencia_obv',
    # 'mfi3c',
    # 'obv1c', 'k_cross_down', 'obv3c', 'breakout_pb_vol', 'hist_cross_up',
    'volume3c', 
    # 'mfi1c', 'lat10', 'estocasticoK3c', 'estocasticoD6c',
    # 'estocasticoD3c', 'roc_snr', 'mfi_oversold',
    # 'k_cross_up',
    # 'reversao_vwap_bw', 'squeeze_alinhado_btc', 'hist_cross_down', 'emAlta5mBtc'
]

target_indicadores2 = [
  "pb1c", "pb3c", "pb6c", "adx1c", "adx3c", "adx6c",
  "atr1c", "atr3c", "atr6c", "lat10", "lat15", "lat20",
  "mfi1c", "mfi3c", "mfi6c", "obv1c", "obv3c", "obv6c",
  "roc1c", "roc3c", "roc6c", "rsi1c", "rsi3c", "rsi6c",
  "btc_up", "emAlta", "macd1c", "macd3c", "macd6c",
  "mm9_1c", "mm9_3c", "mm9_6c", "vwap1c", "vwap3c", "vwap6c",
  "div_obv", "mm20_1c", "mm20_3c", "mm20_6c", "mm50_1c", "mm50_3c", "mm50_6c",
  "roc_snr", "emAlta5m", "force5m9", "lat10BTC", "lat15BTC", "lat20BTC",
  "signal1c", "signal3c", "signal6c", "volume1c", "volume3c", "volume6c",
  "emAlta15m", "emAlta30m", "emAltaBtc", "force15m9", "force30m9", "force5m20",
  "force15m20", "force30m20", "force5mBtc", "k_cross_up",
  "k_oversold", "mm20_1cBtc", "adxBtc30m1c", "adxBtc30m3c", "adxBtc30m6c",
  "bandwidth1c", "bandwidth3c", "bandwidth6c", "emAlta5mBtc", "emAltaCount",
  "force15mBtc", "force30mBtc", "force5m9Btc", "pb_peso_adx", "breakout_vol",
  "emAlta15mBtc", "emAlta30mBtc", "force15m9Btc", "force30m9Btc",
  "histograma1c", "histograma3c", "histograma6c", "k_cross_down", "k_overbought",
  "mfi_oversold", "roc_peso_btc", "hist_cross_up", "macd_cross_up",
  "squeeze_setup", "adxBtc30m_di1c", "adxBtc30m_di3c", "adxBtc30m_di6c",
  "estocasticoD1c", "estocasticoD3c", "estocasticoD6c",
  "estocasticoK1c", "estocasticoK3c", "estocasticoK6c",
  "mfi_overbought", "pb_up_alinhado", "venda_sob_vwap",
  "breakout_pb_vol", "breakout_thrust", "divergencia_obv",
  "hist_cross_down", "macd_cross_down", "roc_up_alinhado",
  "btc_vies_acelera", "impulso_peso_adx", "reversao_vwap_bw",
  "roc_up_reforcado", "compra_sobre_vwap", "rsi_dist_peso_adx",
  "gatilho_kd_oversold", "squeeze_alinhado_btc", "gatilho_kd_overbought",
  "reversao_com_silencio", "impulso_com_alinhamento"
]

target_indicadores2 = [
    "force30m9",
    "volume1c",
    "emAlta30m",
    "force30mBtc",
    "macd1c",
    "adxBtc30m6c",
    "force30m9Btc",
    "adxBtc30m_di1c",
    "force15m20",
    "roc6c",
    "adxBtc30m_di3c",
    "adxBtc30m_di6c",   
    "btc_vies_acelera",
    "roc_up_alinhado",
    "emAlta",   
    "signal1c",
    "force15m9",
    "force5mBtc",
    "force5m9Btc",
    "histograma1c", 
    "rsi1c"
]

target_indicadores2 = [
    'adx30mBtc','adx15mBtc',
    'force5m20','force15m20','force30m20',
    'force5m9','force15m9','force30m9',
    'force5mBtc','force15mBtc','force30mBtc',
    'force5m9Btc','force15m9Btc','force30m9Btc',
    'emAlta5m','emAlta15m','emAlta30m',
    'emAlta5mBtc','emAlta15mBtc','emAlta30mBtc',
    'mm20','mm50',
    'lat10','lat15','lat20',
    'lat10BTC','lat15BTC','lat20BTC'
]

target_indicadores =[
    'force15m9', #63', #0.641321314400094
    'force30m9', #63', #0.641321314400094
    'signal1c', #63', #0.641321314400094
    'mm50_1c', #61', #0.6414353311111313
    'volume1c', #51', #0.6448049263889072
    'histograma1c', #41', #0.645179132348924
    'rsi_dist_peso_adx', #20', #0.645774317422162
    'impulso_peso_adx', #18', #0.6472156001814849
    'volume6c', #16', #0.6462554964192051
    'rsi1c', #15', #0.6453160597006904
    'force15m20', #5', #0.6480941422473654
    'macd1c', #5', #0.6438614781818007
    'macd6c', #5', #0.6423742942546102
    'btc_vies_acelera', #5', #0.6419784748202367
    'mm20_1c', #4', #0.6440629386380465
    'pb1c', #4', #0.6390350062703756
    'signal3c', #4', #0.6361449287509425
    'force5m9', #2', #0.6496813100485578
    'mm20_6c', #2', #0.6485186847794433
    'vwap6c', #2', #0.6469453984386255
    'force5m9Btc', #2', #0.6436491856728366
    'adxBtc30m_di3c', #2', #0.6436491856728366
    'lat20', #2', #0.6406036174845937
    'atr1c', #2', #0.6356370787590904
    'estocasticoK6c', #1', #0.6521108613517772
    'bandwidth1c', #1', #0.6498369982527913
    'lat15BTC', #1', #0.6497839496245911
    'mm20_3c', #1', #0.6494408900362687
    'rsi6c', #1', #0.64925428289132
    'emAltaCount', #1', #0.6488386154845613
    'pb6c', #1', #0.6487622575768001
    'lat20BTC', #1', #0.648650644616148
    'atr3c', #1', #0.6485749384918403
    'pb_peso_adx', #1', #0.6484532837734924
    'mm9_6c', #1', #0.6484394180122128
    'force30m20', #1', #0.6483496962451152
    # 'lat10BTC', #1', #0.6483376933156013
    # 'emAlta15mBtc', #1', #0.6478993214975652
    'mm9_1c', #1', #0.6473912498949672
    'vwap3c', #1', #0.6462036653285379
    'rsi3c', #1', #0.6458674789852885
    # 'force5m20', #1', #0.6457047678692318
    'atr6c', #1', #0.6451248727292619
    # 'mm50_3c', #1', #0.6443539672985434
    # 'mm20_1cBtc', #1', #0.6413284376534816
    # 'roc3c', #1', #0.6412781315268485
    # 'force30m9Btc', #1', #0.6409344639130768
    'adx1c', #1', #0.6400119050003147
    # 'force5mBtc', #1', #0.6387326122917811
    # 'adxBtc30m6c', #1', #0.6381120008188865
    # 'force15mBtc', #1', #0.6374403240659055
    # 'adxBtc30m_di1c', #1', #0.6370925543442001
    # 'force30mBtc', #1', #0.6343320643982997
    # 'force15m9Btc', #1', #0.6342464823646923
    # 'adxBtc30m3c', #1', #0.63387915992938
    # 'adxBtc30m1c', #1', #0.6316927224951097
    # 'adxBtc30m_di6c', #1', #0.6281120307128993
    # 'pb3c', #1', #0.6253063662091846
    # 'bandwidth3c', #1', #0.6240299469344418
    # 'emAlta', #1', #0.6224455277224895
    # 'mm9_3c', #1', #0.6222073705240124
    # 'k_cross_up', #1', #0.6220224888453121
    # 'emAltaBtc', #1', #0.620333738086362
]


target_indicadores2 = [
        "rsi1c",
        "adx1c",
        "atr1c",
        "roc1c",
        "vwap1c",
        "volume1c",
        "obv1c",
        "pb1c",
        "bandwidth1c",
        "macd1c",
        "histograma1c",
        "signal1c",
        "mfi1c",
        "estocasticoK1c",
        "estocasticoD1c",
        "adxBtc30m1c",
    ]
target_indicadores2 = ['estocasticoK6c', 'mm50_1c', 'force15m9', 'force30m9', 'signal1c', 'histograma1c', 'volume1c', 'rsi_dist_peso_adx', 'volume6c', 'mm20_1c']

target_indicadores2 = ['estocasticoK6c', 'mm50_1c', 'force15m9', 'force30m9', 'signal1c', 'histograma1c', 'volume1c', 'rsi_dist_peso_adx', 'volume6c', 'mm20_1c', 'adxBtc30m1c', 'atr6c']
target_indicadores2 = ["force15m9", "volume1c", "mm50_1c", "signal1c", "rsi_dist_peso_adx", "histograma1c"]
# target_indicadores = ['force5m9', 'volume1c', 'mm50_1c', 'force15m9', 'signal1c', 'force30m9', 'rsi_dist_peso_adx', 'histograma1c', 'volume6c']
target_indicadores2 = ['rsi3c', 'force30m9', 'signal1c', 'force15m9', 'mm50_1c', 'volume1c', 'histograma1c', 'volume6c', 'rsi1c']
# target_indicadores = ['pb6c', 'volume1c', 'rsi1c', 'force30m9', 'signal1c', 'force15m9', 'mm50', 'histograma1c', 'macd1c']
# target_indicadores = ['volume1c', 'rsi1c', 'force30m9', 'signal1c', 'force15m9', 'mm50', 'btc_vies_acelera', 'macd1c', 'histograma1c']
# target_indicadores = ['roc1c', 'volume1c', 'rsi1c', 'force30m9', 'signal1c', 'force15m9', 'mm50', 'volume6c', 'histograma1c']
target_indicadores2 =  ['volume1c', 'rsi1c', 'signal1c', 'adxBtc30m1c', 'bandwidth1c', 'force15m9', 'mm20_1c', 'atr1c', 'rsi6c']
target_indicadores = ["mm50_1c", "force15m9", "signal1c", "force30m9", "volume1c",
                        "histograma1c", "rsi_dist_peso_adx", "impulso_peso_adx",
                        "volume6c", "rsi1c", "macd6c", "pb1c", "mm20_1c", "btc_vies_acelera",
                        "force15m20", "macd1c", "mm20_6c", "adxBtc30m_di3c", "atr1c", "lat20",
                        'adxBtc30m1c', 'atr6c', 'estocasticoK6c',]
target_indicadores2 = ['mm20_6c', 'rsi_dist_peso_adx', 'rsi1c', 'volume6c']
# target_indicadores2 = [
#     'rsi3c', 'force30m9', 'signal1c', 'force15m9', 'mm50', 'volume1c', 'histograma1c', 
#     'volume6c', 'rsi1c', 'pb6c', 'macd1c', 'btc_vies_acelera', 'roc1c', 'estocasticoK6c', 'lat10'
# ]
# ===========================
# Runner
# ===========================
def run_core_finder(config_overrides=None, tradesData=None, name_modelo=None, name_dir=None):
    """
    Executa o core finder com configurações customizáveis
    """


    # Aplicar overrides se fornecidos
    if config_overrides:
        for key, value in config_overrides.items():
            if key in globals():
                globals()[key] = value
            else:
                print(f"⚠️ Variável '{key}' não encontrada nas configurações globais")
        # Recalcular dependências
        if 'FEE_BPS' in config_overrides or 'SLIP_BPS' in config_overrides:
            globals()['NET_BPS'] = (globals()['FEE_BPS'] + globals()['SLIP_BPS']) / 1e4
        if 'SEED' in config_overrides:
            globals()['XGB_PARAMS']['seed'] = globals()['SEED']

    # Verificar se já existe a pasta name_dir dentro do diretório name_modelo
    if name_modelo is not None and name_dir is not None:
        caminho_pasta = os.path.join("modelos", str(name_modelo), str(name_dir))
        if os.path.exists(caminho_pasta) and SAVE is True:
            print(f"⚠️ A pasta '{caminho_pasta}' já existe!")
            return
        else:
            print(f"ℹ️ A pasta '{caminho_pasta}' ainda não existe e será criada durante o processo.")

    # ===========================
    # Carregamento dos dados
    # ===========================
    if tradesData is None:
        with open("trades/Est5c.json", "r") as f:
            raw = json.load(f)
            tradesData = raw["data"]

    entradas = [x["entrada"] for x in tradesData]
    
    # print("entradas ---> ", len(entradas))
    num_trades_positivos = sum(1 for d in tradesData if d.get("porcentagemVariacao", 0) > 0)
    num_trades_negativos = sum(1 for d in tradesData if d.get("porcentagemVariacao", 0) < 0)

    XGB_CLS_PARAMS["scale_pos_weight"] = num_trades_negativos / num_trades_positivos

    X_full = pd.DataFrame(entradas)
    X_full.dropna(axis=1, how="all", inplace=True)


    if TARGET == 'variacao':
        variacoes = [x["porcentagemVariacao"] for x in tradesData]
    else:
    # --- alvo: % de lucro LÍQUIDO (em vez de porcentagemVariacao bruta) ---
        variacoes = np.array([x.get("porcentagemVariacao", np.nan) for x in tradesData], dtype=float)
        lucros     = np.array([x.get("lucro", np.nan) for x in tradesData], dtype=float)
        taxas      = np.array([x.get("taxa", 0.0) for x in tradesData], dtype=float)
        investidos = np.array([x.get("valorInvestido", 1.0) for x in tradesData], dtype=float)

        # 1) Preferir lucro líquido em %
        lucro_pct = 100.0 * lucros / np.where(investidos == 0, np.nan, investidos)

        # 2) Fallback: variação líquida = variação bruta - custo%
        variacao_liq_pct = variacoes - 100.0 * (taxas / np.where(investidos == 0, np.nan, investidos))

        # 3) Alvo final em % (líquido)
        variacoes = np.where(np.isfinite(lucro_pct), lucro_pct, variacao_liq_pct)


    y_raw = pd.Series(variacoes, index=X_full.index, dtype=float)

    # ATR por execução (não force se coluna não existe)
    USE_ATR_THIS_RUN = USE_ATR_TARGET and (ATR_COL in X_full.columns)

    # y do modelo (normalizado por ATR, com clipping opcional)
    if USE_ATR_THIS_RUN:
        atr_ser = X_full[ATR_COL].astype(float).shift(ATR_SHIFT_DECISAO)
        mask_valid = atr_ser.notna()
        X_full = X_full.loc[mask_valid].copy()
        y_raw  = y_raw.loc[mask_valid]
        atr_ser = atr_ser.loc[mask_valid]
        y = (y_raw / atr_ser.clip(lower=EPS_VOL)).astype(float)
        if CLIP_TARGET:
            y = y.clip(lower=-CLIP_ATR, upper=+CLIP_ATR)
    else:
        y = y_raw.copy()

    # === novo ===
    # y_cls: rótulo binário para MODO="cls"
    if MODO == "cls":
        if USE_SUCCESS_RAW:
            y_cls = ((y_raw - NET_BPS) >= THRESHOLD_RAW).astype(int)

        else:
            # usa y (norm ATR) já construído acima

            y_cls = (pd.Series(y, index=y_raw.index) >= THRESHOLD_ATR).astype(int)


    indice = target_indicadores.copy()
    colunas_existentes = filtrar_colunas_existentes(X_full, indice)
    if len(colunas_existentes) == 0:
        print("⚠️ Nenhuma das colunas desejadas existe no DataFrame de entrada.")
        sys.exit(0)

    # ===========================
    # Loop principal
    # ===========================
    resultados = []
    melhor_rmse_global = float('inf')
    melhor_topk_global = float('-inf')
    melhor_core_global = []
    melhor_score_global = float('inf')

    print("\n" + "🔺"*30)
    print("🚀 INICIANDO OS TESTES DE SELEÇÃO DE INDICADORES 🚀")
    print("🔻"*30 + "")
    print(f"\n🕐 {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    print(f"ℹ️  Total de colunas: {len(X_full.columns)} | Indicadores-alvo existentes: {len(colunas_existentes)}")

    if TEST_ALL_TOGETHER:
        print("🔄 Modo: TESTANDO TODAS AS FEATURES JUNTAS")
        # Testar todas as features juntas em um modelo único
        core = colunas_existentes.copy()
        core_seed = "ALL_FEATURES"
        
        colunas_validas_core = filtrar_colunas_existentes(X_full, core)
        
        if USE_ATR_THIS_RUN:
            rows_ok = X_full[colunas_validas_core + [ATR_COL]].dropna().index
            X_core = X_full.loc[rows_ok, colunas_validas_core]
        else:
            X_core = X_full[colunas_validas_core].dropna()

        if USAR_FILTRO_CORR:
            X_core = drop_high_corr_columns(X_core, thr=CORR_THR)

        if len(X_core) < (N_SPLITS + 1):
            print("⛔ Poucos dados após remoção de NaNs.")
            return

        y_core_norm = y.loc[X_core.index].values
        y_core_raw  = y_raw.loc[X_core.index].values

        if MODO == "reg":
            melhor_rmse, melhor_topk = avaliar_modelo(X_core, y_core_norm, y_topk=(y_core_raw if EVAL_TOPK_ON_RAW else None))
        else:
            y_core_bin = y_cls.loc[X_core.index].values
            melhor_rmse, melhor_topk = avaliar_modelo_cls(X_core, y_core_bin)
        
        melhor_score = calc_score(melhor_rmse, melhor_topk, core_size=len(core))

        if MODO == "reg":
            print(f"🔧 RMSE: {melhor_rmse:.4f} | TopK({int(TOPK_FRAC*100)}%): {melhor_topk:.4f} | Score: {melhor_score:.6f} ({SELECT_BY})")
        else:
            print(f"🔧 (-AUC): {melhor_rmse:.4f} | TopK-prec({int(TOPK_FRAC*100)}%): {melhor_topk:.4f} | Score: {melhor_score:.6f} ({SELECT_BY})")

        # Salvar resultado único
        resultado_dict = {
            "core_inicial": core_seed,
            "rmse_final": melhor_rmse,
            "topk_final": melhor_topk,
            "score_final": melhor_score,
            "core_final": core.copy(),
            "rodadas": 0
        }
        resultados.append(resultado_dict)
        
    else:
        print("🔄 Modo: FEATURE SELECTION AUTOMÁTICO")
        
        for count, item in enumerate(colunas_existentes, start=1):
            if any(item == r.get("core_inicial") for r in resultados):
                print(f"\n⏭️  Rodada {count}/{len(colunas_existentes)} — '{item}' já avaliado. Pulando...")
                continue

            core = [item]
            core_seed = core[0]
            candidatos = [c for c in colunas_existentes if c != item]

            print(f"\n\n🟢 Rodada {count}/{len(colunas_existentes)} — Core inicial: {core[0]}")
            colunas_validas_core = filtrar_colunas_existentes(X_full, core)

            # exige ATR válido apenas se USE_ATR_THIS_RUN=True
            if USE_ATR_THIS_RUN:
                rows_ok = X_full[colunas_validas_core + [ATR_COL]].dropna().index
                X_core = X_full.loc[rows_ok, colunas_validas_core]
            else:
                X_core = X_full[colunas_validas_core].dropna()

            if USAR_FILTRO_CORR:
                X_core = drop_high_corr_columns(X_core, thr=CORR_THR)

            if len(X_core) < (N_SPLITS + 1):
                print("⛔ Poucos dados após remoção de NaNs. Pulando este core.")
                continue

            y_core_norm = y.loc[X_core.index].values
            y_core_raw  = y_raw.loc[X_core.index].values

            if MODO == "reg":
                m1, m2 = avaliar_modelo(X_core, y_core_norm, y_topk=(y_core_raw if EVAL_TOPK_ON_RAW else None))
            else:
                # alinhe y_cls ao índice do X_core
                y_core_bin = y_cls.loc[X_core.index].values
                m1, m2 = avaliar_modelo_cls(X_core, y_core_bin)
            melhor_rmse, melhor_topk = m1, m2
            melhor_score = calc_score(melhor_rmse, melhor_topk, core_size=len(core))

            # onde imprime o resultado do core
            if MODO == "reg":
                print(f"🔧 RMSE: {melhor_rmse:.4f} | TopK({int(TOPK_FRAC*100)}%): {melhor_topk:.4f} | Score: {melhor_score:.6f} ({SELECT_BY})")
            else:
                print(f"🔧 (-AUC): {melhor_rmse:.4f} | TopK-prec({int(TOPK_FRAC*100)}%): {melhor_topk:.4f} | Score: {melhor_score:.6f} ({SELECT_BY})")

            if is_better(melhor_score, melhor_score_global):
                melhor_score_global = melhor_score
                melhor_core_global  = core.copy()
                melhor_rmse_global  = melhor_rmse
                melhor_topk_global  = melhor_topk

            sem_melhora = 0
            rodadas = 0

            while TESTE_COM_INDICADORES and len(candidatos) > 0 and rodadas < MAX_RODADAS:
                rodadas += 1
                print(f"\n\t🟡 Buscando melhor indicador extra (tentativa {rodadas})")
                melhorias = []
                total_cands = len(candidatos)

                for i, indicador in enumerate(candidatos, start=1):
                    if indicador not in X_full.columns:
                        print_dots('▶️ ', count=i, max_dots=total_cands, extra='(ausente)')
                        continue

                    colunas_teste = core + [indicador]
                    colunas_teste = filtrar_colunas_existentes(X_full, colunas_teste)

                    if USE_ATR_THIS_RUN:
                        rows_ok = X_full[colunas_teste + [ATR_COL]].dropna().index
                        X_teste = X_full.loc[rows_ok, colunas_teste]
                    else:
                        X_teste = X_full[colunas_teste].dropna()

                    if USAR_FILTRO_CORR:
                        X_teste = drop_high_corr_columns(X_teste, thr=CORR_THR)

                    if len(X_teste) < (N_SPLITS + 1):
                        print_dots('▶️ ', count=i, max_dots=total_cands, extra='(poucos dados)')
                        continue

                    y_teste_norm = y.loc[X_teste.index].values
                    y_teste_raw  = y_raw.loc[X_teste.index].values

                    if MODO == "reg":
                        rmse, topk_mean = avaliar_modelo(
                            X_teste, y_teste_norm,
                            y_topk=(y_teste_raw if EVAL_TOPK_ON_RAW else None)
                        )
                    else:
                        y_teste_bin = y_cls.loc[X_teste.index].values
                        rmse, topk_mean = avaliar_modelo_cls(X_teste, y_teste_bin)

                    melhorias.append((indicador, rmse, topk_mean))
                    cand_score = calc_score(rmse, topk_mean, core_size=(len(core)+1))

                    # Mensagem amigável
                    if MODO == "reg":
                        extra = f" {indicador} → RMSE={rmse:.4f} | TopK={topk_mean:.4f} | Score={cand_score:.6f}"
                    else:
                        extra = f" {indicador} → (-AUC)={rmse:.4f} | TopK-prec={topk_mean:.4f} | Score={cand_score:.6f}"

                    print_dots('▶️ ', count=i, max_dots=total_cands, extra=extra)

                    cand_score = calc_score(rmse, topk_mean, core_size=(len(core)+1))
                    extra = f" {indicador} → RMSE={rmse:.4f} | TopK={topk_mean:.4f} | Score={cand_score:.6f}"
                    print_dots('▶️ ', count=i, max_dots=total_cands, extra=extra)

                if not melhorias:
                    print("\n\t🟠 Nenhuma melhoria possível com os candidatos restantes.")
                    break

                melhorias.sort(key=chave)
                melhor_indicador, novo_rmse, novo_topk = melhorias[0]
                novo_score = calc_score(novo_rmse, novo_topk, core_size=len(core)+1)

                if is_better(novo_score, melhor_score):
                    core.append(melhor_indicador)
                    candidatos.remove(melhor_indicador)
                    melhor_rmse, melhor_topk, melhor_score = novo_rmse, novo_topk, novo_score
                    print(f"\n\t☑️  Adicionado: {melhor_indicador} | RMSE: {melhor_rmse:.4f} | TopK: {melhor_topk:.4f} | Score: {melhor_score:.6f}")

                    # Reciclagem
                    if len(core) >= MIN_CORE_FOR_RECYCLE:
                        last_added = melhor_indicador
                        houve_melhora = True
                        while houve_melhora:
                            houve_melhora = False
                            for ind in list(core):
                                if ind == last_added:
                                    continue
                                if FIXAR_SEMENTE_NO_CORE and ind == core_seed:
                                    continue

                                core_teste = [c for c in core if c != ind]
                                if FIXAR_SEMENTE_NO_CORE and core_seed not in core_teste:
                                    continue

                                colunas_validas = filtrar_colunas_existentes(X_full, core_teste)
                                if USE_ATR_THIS_RUN:
                                    rows_ok = X_full[colunas_validas + [ATR_COL]].dropna().index
                                    X_teste = X_full.loc[rows_ok, colunas_validas]
                                else:
                                    X_teste = X_full[colunas_validas].dropna()

                                if USAR_FILTRO_CORR:
                                    X_teste = drop_high_corr_columns(X_teste, thr=CORR_THR)

                                if len(X_teste) < (N_SPLITS + 1):
                                    continue

                                y_teste_norm = y.loc[X_teste.index].values
                                y_teste_raw  = y_raw.loc[X_teste.index].values

                                if MODO == "reg":
                                    rmse, topk_mean = avaliar_modelo(
                                        X_teste, y_teste_norm,
                                        y_topk=(y_teste_raw if EVAL_TOPK_ON_RAW else None)
                                    )
                                else:
                                    y_teste_bin = y_cls.loc[X_teste.index].values
                                    rmse, topk_mean = avaliar_modelo_cls(X_teste, y_teste_bin)

                                melhorias.append((indicador, rmse, topk_mean))
                                cand_score = calc_score(rmse, topk_mean, core_size=(len(core)+1))

                                # Mensagem amigável
                                if MODO == "reg":
                                    extra = f" {indicador} → RMSE={rmse:.4f} | TopK={topk_mean:.4f} | Score={cand_score:.6f}"
                                else:
                                    extra = f" {indicador} → (-AUC)={rmse:.4f} | TopK-prec={topk_mean:.4f} | Score={cand_score:.6f}"

                                print_dots('▶️ ', count=i, max_dots=total_cands, extra=extra)

                                score_teste = calc_score(rmse, topk_mean, core_size=len(core))
                                if is_better(score_teste, melhor_score):
                                    print(f"\t\t♻️  Removido: {ind} → RMSE: {rmse:.4f} | TopK: {topk_mean:.4f} | Score: {score_teste:.6f} (↑)")
                                    core = core_teste
                                    melhor_rmse, melhor_topk, melhor_score = rmse, topk_mean, score_teste
                                    if ind not in candidatos:
                                        candidatos.append(ind)
                                    houve_melhora = True
                                    break
                else:
                    sem_melhora += 1
                    print(f"\n\t🟠 Sem melhora. Score novo={novo_score:.6f} vs melhor={melhor_score:.6f}  ({sem_melhora}/{PACIENCIA})")
                    if sem_melhora >= PACIENCIA:
                        print("\t⛳ Parando por estagnação.")
                        break

            # Salvar resultado desta rodada
            resultado_dict = {
                "core_inicial": core_seed,
                "core_final": core.copy(),
                "rmse_final": melhor_rmse,
                "topk_final": melhor_topk,
                "score_final": melhor_score,
                "rodadas": rodadas
            }
            resultados.append(resultado_dict)

    # ===========================
    # Salvamento dos resultados
    # ===========================
    os.makedirs("relatorios", exist_ok=True)
    file_path = f"relatorios/corefinder_{timestamp()}.csv"

    df_res = pd.DataFrame(resultados).copy()
    if len(df_res) == 0:
        print("\n⚠️  Nenhum resultado válido encontrado para salvar CSV/modelos.")
        return

    if 'score_final' not in df_res.columns:
        df_res['score_final'] = df_res.apply(lambda r: calc_score(r['rmse_final'], r['topk_final']), axis=1)

    # Ordenação estável
    if SELECT_BY == 'rmse':
        df_res = df_res.sort_values(['rmse_final', 'score_final'], ascending=[True, True], na_position='last')
    elif SELECT_BY == 'topk':
        df_res = df_res.sort_values(['topk_final', 'score_final'], ascending=[False, True], na_position='last')
    else:
        df_res = df_res.sort_values(['score_final', 'topk_final', 'rmse_final'], ascending=[True, False, True], na_position='last')

    linha_final = pd.DataFrame([{
        "tipo": "final",
        "criterio": SELECT_BY,
        "rmse_final_best": df_res.iloc[0]['rmse_final'] if len(df_res) else None,
        "topk_final_best": df_res.iloc[0]['topk_final'] if len(df_res) else None,
        "score_final_best": df_res.iloc[0]['score_final'] if len(df_res) else None,
        "core_final_best": df_res.iloc[0]['core_final'] if len(df_res) else None,
        "gerado_em": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }])

    df_out = pd.concat([df_res, linha_final], ignore_index=True)
    df_out.to_csv(file_path, index=False)

    print(f"\n📄 Resultados salvos em: {file_path}")

    # ===========================
    # Salvar modelos encontrados
    # ===========================
    if len(resultados) > 0:
        # Ordenar resultados por score (melhor primeiro)
        resultados_ordenados = sorted(resultados, key=lambda r: r['score_final'])

        # Determinar quantos modelos salvar
        if SALVAR_N_MODELOS == 0:
            modelos_para_salvar = resultados_ordenados
            print(f"\n🏆 Salvando TODOS os {len(modelos_para_salvar)} modelos encontrados...")
        else:
            n_modelos = min(SALVAR_N_MODELOS, len(resultados_ordenados))
            modelos_para_salvar = resultados_ordenados[:n_modelos]
            print(f"\n🏆 Salvando os {n_modelos} melhores modelos...")

        # Criar pasta para os modelos
        model_timestamp = timestamp()
        if name_modelo is None:
            name_modelo = model_timestamp
        if name_dir is None:
            name_dir = "default"

        # if MODO == "cls":
        #     suffix = f"_b"
        # else:
        #     suffix = f"_b"

        model_dir = f"modelos/{name_modelo}/{name_dir}/{MODO}"
        os.makedirs(model_dir, exist_ok=True)

        print(f"📁 Pasta dos modelos: {model_dir}")

        modelos_salvos = []

        for i, resultado in enumerate(modelos_para_salvar, 1):
            core = resultado['core_final']
            core_inicial = resultado['core_inicial']

            print(f"\n🔧 [{i}/{len(modelos_para_salvar)}] Treinando modelo com core inicial '{core_inicial}':")
            print(f"   Core final: {core}")
            print(f"   RMSE (CV): {resultado['rmse_final']:.4f}")
            print(f"   TopK (CV): {resultado['topk_final']:.4f}")
            print(f"   Score (CV): {resultado['score_final']:.6f}")

            # Preparar dados alinhados para treinar o modelo
            X_final = pd.DataFrame(X_full[core]).dropna()
            y_final_norm = y.loc[X_final.index]
            y_final_raw  = y_raw.loc[X_final.index]  # bruto p/ P&L


            # Split temporal simples para treino final
            cut0 = int(len(X_final) * TRAIN_FRAC)
            cut1 = int(len(X_final) * (TRAIN_FRAC + VAL_FRAC))
            GAP = EMBARGO

            # Faixas com embargo
            tr_end = max(0, cut0 - GAP)
            val_start = cut0 + GAP
            val_end = max(cut1 - GAP, val_start)
            te_start = min(len(X_final), cut1 + GAP)

            X_tr, y_tr = X_final.iloc[:tr_end].values, y_final_norm.iloc[:tr_end].values
            X_val, y_val = X_final.iloc[val_start:val_end].values, y_final_norm.iloc[val_start:val_end].values
            X_te,  y_te_norm = X_final.iloc[te_start:].values, y_final_norm.iloc[te_start:].values
            y_te_raw = y_final_raw.iloc[te_start:].values  # para Top-K bruto


            # Fallback: pode não haver validação
            if len(X_val) == 0:
                X_val = None
                y_val = None

            # --- MODO classificação: montar rótulos binários alinhados e substituir nos conjuntos ---
            if MODO == "cls":
                # rótulos binários alinhados ao X_final

                y_final_bin = y_cls.loc[X_final.index].values.astype(int)
                y_te_bin = y_final_bin[te_start:]

                # substituir rótulos de treino/val pelos binários
                y_tr = y_final_bin[:tr_end]
                y_val = (y_final_bin[val_start:val_end] if X_val is not None else None)

            # Pode não haver validação
            if len(X_val) == 0:
                X_val = None
                y_val = None

            # Pesos também no treino final
            if MODO == "reg":
                w_tr = make_weights(y_tr) if USE_SAMPLE_WEIGHTS and len(X_tr) > 0 else None
                w_val = make_weights(y_val) if (USE_SAMPLE_WEIGHTS and X_val is not None and y_val is not None and len(y_val) > 0) else None
            else:
                w_tr = None
                w_val = None
                # Se houver desbalanceamento, prefira XGB_CLS_PARAMS["scale_pos_weight"] = N_neg/N_pos

            # Treinar modelo final
            bst = treinar_booster(X_tr, y_tr, X_val, y_val, w_tr2=w_tr, w_val=w_val)

            # >>> NOVO: Feature Importance apenas para TEST_ALL_TOGETHER
            feature_importance_data = None
            if TEST_ALL_TOGETHER:
                # Debug: verificar se o modelo tem importâncias
                try:
                    importance_gain = bst.get_score(importance_type='gain')
                    importance_weight = bst.get_score(importance_type='weight') 
                    importance_cover = bst.get_score(importance_type='cover')
                    
                    print(f"   🔍 Debug - Features encontradas: {len(importance_gain)}")
                    print(f"   🔍 Debug - Features esperadas: {len(core)}")
                    
                    # Se não há importâncias, pode ser problema de nomes das features
                    if len(importance_gain) == 0:
                        print("   ⚠️ Nenhuma importância encontrada - verificando nomes das features...")
                        # Tentar com nomes alternativos (XGBoost pode usar f0, f1, f2...)
                        importance_gain = bst.get_score(importance_type='gain')
                        all_features = list(importance_gain.keys())
                        print(f"   🔍 Features no modelo: {all_features[:10]}...")  # primeiras 10
                
                    # Organizar dados
                    feature_importance_data = {}
                    total_gain = sum(importance_gain.values()) or 1.0
                    
                    # Mapear features: se XGBoost usar f0,f1,f2... mapear de volta para nomes originais
                    if all(f.startswith('f') and f[1:].isdigit() for f in importance_gain.keys()):
                        # XGBoost usou f0, f1, f2... -> mapear de volta
                        for i, feature in enumerate(core):
                            fname = f"f{i}"
                            feature_importance_data[feature] = {
                                'gain': importance_gain.get(fname, 0.0),
                                'weight': importance_weight.get(fname, 0.0),
                                'cover': importance_cover.get(fname, 0.0),
                                'gain_normalized': importance_gain.get(fname, 0.0) / total_gain
                            }
                    else:
                        # XGBoost usou nomes originais
                        for feature in core:
                            feature_importance_data[feature] = {
                                'gain': importance_gain.get(feature, 0.0),
                                'weight': importance_weight.get(feature, 0.0),
                                'cover': importance_cover.get(feature, 0.0),
                                'gain_normalized': importance_gain.get(feature, 0.0) / total_gain
                            }
                    
                except Exception as e:
                    print(f"   ⚠️ Erro ao extrair feature importance: {e}")
                    feature_importance_data = None
                
                # Salvar CSV separado ordenado por gain (apenas se tiver dados válidos)
                if feature_importance_data and any(data['gain'] > 0 for data in feature_importance_data.values()):
                    import_df = pd.DataFrame([
                        {
                            'feature': feat,
                            'gain': data['gain'],
                            'weight': data['weight'], 
                            'cover': data['cover'],
                            'gain_normalized': data['gain_normalized'],
                            'gain_rank': rank
                        }
                        for rank, (feat, data) in enumerate(
                            sorted(feature_importance_data.items(), key=lambda x: x[1]['gain'], reverse=True), 
                            start=1
                        )
                    ])
                    
                    importance_csv_path = f"{model_dir}/feature_importance_{core_inicial}.csv"
                    import_df.to_csv(importance_csv_path, index=False)
                    print(f"   📊 Feature Importance salvo em: {importance_csv_path}")
                    
                    # Mostrar top 5 features
                    top5 = import_df.head(5)
                    print("   🏆 Top 5 Features:")
                    for _, row in top5.iterrows():
                        print(f"      {row['gain_rank']}. {row['feature']}: {row['gain']:.4f} ({row['gain_normalized']:.2%})")
                else:
                    print("   ⚠️ Nenhuma importância válida encontrada para salvar CSV")

            # Nome do modelo com core_inicial
            model_name = f"{core_inicial}"
            model_path = f"{model_dir}/{model_name}.json"

            # Salvar modelo
            bst.save_model(model_path)

            # Avaliação no conjunto de teste (RMSE no alvo do treino; Top-K no bruto)
            # Previsão no teste
            pred_te = bst.predict(xgb.DMatrix(X_te)) if len(X_te) > 0 else np.array([])
            if MODO == "reg":
                rmse_te = float(np.sqrt(mean_squared_error(y_te_norm, pred_te))) if len(pred_te)>0 else np.nan
                # TopK no BRUTO
                if len(pred_te)>0:
                    k = max(1, int(len(pred_te) * TOPK_FRAC))
                    idx_topk = np.argsort(pred_te)[::-1][:k]
                    topk_te = float(np.mean(y_te_raw[idx_topk]) - NET_BPS)
                else:
                    topk_te = np.nan
                meta_extra = {"rmse_teste": rmse_te, "topk_teste": topk_te}
            else:
                # Classificação: probabilidades
                if len(pred_te)>0 and len(np.unique(y_te_bin))>1:
                # if len(pred_te)>0 and len(np.unique(y_te_bin))>1:
                    auc_te = float(roc_auc_score(y_te_bin, pred_te))
                    try:
                        logloss_te = float(log_loss(y_te_bin, pred_te, labels=[0,1]))
                    except:
                        logloss_te = np.nan
                    k = max(1, int(len(pred_te) * TOPK_FRAC))
                    idx_topk = np.argsort(pred_te)[::-1][:k]
                    topk_prec_te = float(np.mean(y_te_bin[idx_topk]))
                else:
                    auc_te = logloss_te = topk_prec_te = np.nan
                meta_extra = {"auc_teste": auc_te, "logloss_teste": logloss_te, "topk_precision_teste": topk_prec_te}

            # Salvar metadados
            meta = {
                "features": core,
                "core_inicial": core_inicial,
                "rank": i,
                "select_by": SELECT_BY,
                "W_topk": W_TOPK,
                "topk_frac": TOPK_FRAC,
                "use_atr_target": USE_ATR_THIS_RUN,
                "atr_col": ATR_COL if USE_ATR_THIS_RUN else None,
                "clip_target": CLIP_TARGET,
                "clip_atr": CLIP_ATR if CLIP_TARGET else None,
                "use_sample_weights": USE_SAMPLE_WEIGHTS,
                "alpha_weight": ALPHA_WEIGHT if USE_SAMPLE_WEIGHTS else None,
                "use_pos_neg_balance": USE_POS_NEG_BALANCE if MODO == "reg" else None,
                "rmse_final": resultado['rmse_final'],
                "topk_final": resultado['topk_final'],
                "score_final": resultado['score_final'],
                # "rmse_teste": rmse_te,
                # "topk_teste": topk_te,
                "gerado_em": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            meta.update(meta_extra)
            # aqui entram os extras do MODO
            meta.update({
                "modo": MODO,
                "use_success_raw": USE_SUCCESS_RAW if MODO=="cls" else None,
                "threshold_raw": THRESHOLD_RAW if (MODO=="cls" and USE_SUCCESS_RAW) else None,
                "threshold_atr": THRESHOLD_ATR if (MODO=="cls" and not USE_SUCCESS_RAW) else None,
            })
            
            # >>> NOVO: Adicionar feature importance aos metadados (apenas TEST_ALL_TOGETHER)
            if feature_importance_data is not None:
                meta["feature_importance"] = feature_importance_data
                meta["top_features_by_gain"] = sorted(
                    feature_importance_data.items(), 
                    key=lambda x: x[1]['gain'], 
                    reverse=True
                )[:10]  # top 10
            # meta.update(meta_extra)   # aqui você já incluiu rmse/topk (reg) ou auc/logloss/topk_precision (cls)


            meta_path = f"{model_dir}/{model_name}.meta.json"
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

            # Adicionar informações específicas do modo para o resumo
            resumo_modelo = {
                "rank": i,
                "core_inicial": core_inicial,
                "model_path": model_path,
                "meta_path": meta_path,
                "score": resultado['score_final']
            }
            resumo_modelo.update(meta_extra)
            modelos_salvos.append(resumo_modelo)

            print(f"   💾 Modelo salvo: {model_path}")
            if MODO == "reg":
                print(f"   📊 Teste - RMSE: {meta_extra.get('rmse_teste', 'N/A'):.4f}, TopK bruto líquido: {meta_extra.get('topk_teste', 'N/A'):.4f}")
            else:
                print(f"   📊 Teste - AUC: {meta_extra.get('auc_teste', 'N/A'):.4f}, LogLoss: {meta_extra.get('logloss_teste', 'N/A'):.4f}, TopK Precision: {meta_extra.get('topk_precision_teste', 'N/A'):.4f}")

        # Salvar resumo dos modelos
        resumo_path = f"{model_dir}/_resumo_modelos.json"
        with open(resumo_path, "w") as f:
            json.dump({
                "timestamp": model_timestamp,
                "total_modelos": len(modelos_salvos),
                "melhor_score": modelos_salvos[0]['score'] if modelos_salvos else None,
                "modelos": modelos_salvos,
                "configuracoes": {
                    "select_by": SELECT_BY,
                    "W_topk": W_TOPK,
                    "topk_frac": TOPK_FRAC,
                    "use_atr_target": USE_ATR_THIS_RUN,
                    "clip_target": CLIP_TARGET,
                    "use_sample_weights": USE_SAMPLE_WEIGHTS,
                    "use_pos_neg_balance": USE_POS_NEG_BALANCE if MODO == "reg" else None
                }
            }, f, indent=2)

        # Salvar cópia do resultado CSV na pasta dos modelos
        resultado_csv_path = f"{model_dir}/_resultados_completos.csv"
        df_out.to_csv(resultado_csv_path, index=False)

        print(f"\n✅ Salvamento concluído!")
        print(f"📋 Resumo salvo em: {resumo_path}")
        print(f"📊 Resultados completos salvo em: {resultado_csv_path}")
        print(f"🏆 Melhor modelo: {modelos_salvos[0]['core_inicial']} (Score: {modelos_salvos[0]['score']:.6f})")
    else:
        print("\n⚠️  Nenhum resultado válido encontrado para salvar modelos.")
    return { "model_timestamp": model_timestamp,
            "feature_importance": import_df,
            "modelos_salvos": resultados_ordenados,
            # "resumo_path": resumo_path,
            # "resultado_csv_path": resultado_csv_path,
            # "melhor_modelo": modelos_salvos[0]['core_inicial'],
            # "melhor_score": modelos_salvos[0]['score']
    }

# ===========================
# Main
# ===========================
if __name__ == "__main__":
    run_core_finder()