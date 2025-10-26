# walk_forward_core.py
# Gerenciador mínimo de janelas deslizantes (rolling/expanding) com embargo e passo configuráveis.
# ⛳️ Objetivo: fornecer (train_start, train_end, test_start, test_end)
#              para você PLUGAR suas funções independentes.
#
# 🔧 Onde plugar:
#   - TREINO:         # >>> train_fn(train_start, train_end)
#   - SELEÇÃO INTERNA # >>> inner_select_fn(train_start, train_end)
#   - TESTE/VAL:      # >>> test_fn(test_start, test_end, contexto=...)
#
# Obs.: usa pandas para DateOffset (meses/semanas/dias/horas).

from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass
class WFConfig:
    # Horizonte total do dataset
    data_start: pd.Timestamp
    data_end:   pd.Timestamp

    # Tamanho das janelas
    train_window: pd.DateOffset          # ex.: pd.DateOffset(months=6)
    test_window:  pd.DateOffset          # ex.: pd.DateOffset(months=1)

    # Passo do deslizamento
    step: pd.DateOffset                  # ex.: pd.DateOffset(months=1)

    # Modo: expanding (cresce desde data_start) ou rolling (janela fixa)
    expanding: bool = False

    # Embargo entre fim do treino e início do teste
    embargo: pd.DateOffset = pd.DateOffset(days=0)


def _advance(ts: pd.Timestamp, off: pd.DateOffset) -> pd.Timestamp:
    return ts + off


def iter_windows(cfg: WFConfig):
    """
    Gera tuplas (train_start, train_end, test_start, test_end) ao longo do período.
    Regras:
      - anchor = train_end (move com 'step')
      - expanding=True  -> train_start = data_start
        expanding=False -> train_start = anchor - train_window
      - test_start = train_end + embargo
      - test_end   = test_start + test_window (cortado em data_end)
    Para quando test_start ultrapassar data_end.
    """
    anchor = cfg.data_start

    while True:
        train_end = anchor
        if train_end > cfg.data_end:
            break

        # train_start conforme modo
        if cfg.expanding:
            train_start = cfg.data_start
        else:
            train_start = train_end - cfg.train_window

        # garantia de limites
        if train_start < cfg.data_start:
            train_start = cfg.data_start

        test_start = _advance(train_end, cfg.embargo)
        if test_start > cfg.data_end:
            break

        test_end = _advance(test_start, cfg.test_window)
        if test_end > cfg.data_end:
            test_end = cfg.data_end

        # sanidade: só emite janelas com ordem válida
        if train_start < train_end and test_start < test_end:
            yield (train_start, train_end, test_start, test_end)

        # avança o anchor pelo passo
        anchor = _advance(anchor, cfg.step)
        if anchor > cfg.data_end:
            break


def run_walk_forward(cfg: WFConfig):
    """
    Loop principal mínimo.
    Apenas itera janelas e indica onde suas funções independente entram.
    """
    for i, (tr_s, tr_e, te_s, te_e) in enumerate(iter_windows(cfg), start=1):
        print(f"\n=== Passo {i} ===")
        print(f"Treino: {tr_s} → {tr_e}")
        print(f"Teste : {te_s} → {te_e}")

        # ---------------------------
        # (1) SELEÇÃO INTERNA (opcional) — dentro do TREINO
        # >>> inner_ctx = inner_select_fn(tr_s, tr_e)
        inner_ctx = None  # opcional

        # ---------------------------
        # (2) TREINO DO MODELO — usa SOMENTE [tr_s, tr_e)
        # >>> model_ctx = train_fn(tr_s, tr_e, selecao=inner_ctx)
        model_ctx = None  # substitua quando integrar

        # ---------------------------
        # (3) TESTE/VALIDAÇÃO — usa SOMENTE [te_s, te_e)
        #     Passe apenas timestamps; suas funções resolvem dados, logs e métricas.
        # >>> test_metrics = test_fn(te_s, te_e, modelo=model_ctx, selecao=inner_ctx)
        # >>> save_fn(i, tr_s, tr_e, te_s, te_e, test_metrics)    # (se quiser logar aqui)
        pass


# ===== Exemplo de uso mínimo =====
if __name__ == "__main__":
    cfg = WFConfig(
        data_start = pd.Timestamp("2023-01-01"),
        data_end   = pd.Timestamp("2024-12-31"),

        # Ex.: janelas mensais
        train_window = pd.DateOffset(months=6),
        test_window  = pd.DateOffset(months=1),
        step         = pd.DateOffset(months=1),

        expanding = False,                     # True = acumulando; False = rolling fixo
        embargo   = pd.DateOffset(days=1),     # gap entre treino→teste
    )

    run_walk_forward(cfg)