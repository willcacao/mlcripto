# backtest_windows_manager.py
# Gerenciador de backtests com janelas deslizantes (rolling/expanding) + embargo.
# Foquei apenas na orquestração. Você pluga suas funções de dados/treino/avaliação nos pontos marcados.

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Optional, Dict, Any, Tuple
import pandas as pd
import numpy as np


# =========================
# CONFIGURAÇÕES PRINCIPAIS
# =========================
@dataclass
class WFConfig:
    # Horizonte total do seu dataset (timestamps absolutos)
    data_start: pd.Timestamp
    data_end:   pd.Timestamp

    # Granularidade do calendário (use 1D, 1W, 'MS' (Month Start), 'M' (Month End) etc.)
    # Dicas:
    #  - Para meses, use step="MS" ou "M". Para semanas, "W-MON" (semana iniciando na segunda).
    #  - Para diários, "1D". Para 4h, "4H" (se seu índice for por candle).
    calendar_step: str = "MS"   # "MS" = começo do mês; "M" = fim do mês; "1W"; "1D"; "4H", etc.

    # Tamanho das janelas
    train_window: pd.DateOffset = pd.DateOffset(months=6)   # quanto tempo usar para treino
    test_window:  pd.DateOffset = pd.DateOffset(months=1)   # quanto tempo usar para teste

    # Passo do deslizamento (quanto “anda” por iteração)
    step: pd.DateOffset = pd.DateOffset(months=1)

    # Rolling vs Expanding
    # - expanding=True: o treino começa sempre em data_start e cresce até o fim da janela
    # - expanding=False: rolling fixo: usa somente os últimos "train_window"
    expanding: bool = False

    # Embargo (gap) entre o fim do treino e o começo do teste (para evitar contágio temporal)
    embargo: pd.DateOffset = pd.DateOffset(days=0)

    # Inner CV (opcional) – apenas controle de quantos splits você gostaria (se for usar nested CV)
    inner_splits: int = 0  # 0 = desliga inner CV aqui (você pode usar seu próprio módulo por fora)

    # Regras de parada: mínimo de observações no bloco final
    min_train_samples: int = 50
    min_test_samples:  int = 30


@dataclass
class WFWindow:
    # Janela gerada
    train_start: pd.Timestamp
    train_end:   pd.Timestamp
    test_start:  pd.Timestamp
    test_end:    pd.Timestamp

    # Métodos utilitários
    def as_dict(self) -> Dict[str, str]:
        return {
            "train_start": self.train_start.isoformat(),
            "train_end":   self.train_end.isoformat(),
            "test_start":  self.test_start.isoformat(),
            "test_end":    self.test_end.isoformat(),
        }


class WindowFactory:
    """Gera janelas deslizantes conforme WFConfig."""

    def __init__(self, cfg: WFConfig):
        self.cfg = cfg

    def _align_calendar_points(self) -> List[pd.Timestamp]:
        """
        Gera pontos do calendário entre data_start e data_end segundo calendar_step.
        Esses pontos servem como 'âncoras' para começar cada passo de janela.
        """
        # Observação: Se seu dataset usa candles (ex.: 4H), defina calendar_step='4H'
        # e garanta que data_start/data_end estejam alinhados ao índice.
        pts = pd.date_range(self.cfg.data_start, self.cfg.data_end, freq=self.cfg.calendar_step)
        # Garante inclusão do end exato, se não cair na grade.
        if pts.empty or pts[-1] < self.cfg.data_end:
            pts = pts.append(pd.DatetimeIndex([self.cfg.data_end]))
        return list(pts)

    def generate(self) -> Iterable[WFWindow]:
        """
        Cria janelas deslizantes:
          - expanding=False: train = [t - train_window, t), test = [t + embargo, t + embargo + test_window)
          - expanding=True:  train = [data_start, t),     test = [t + embargo, t + embargo + test_window)
          e desloca t por 'step' até ultrapassar data_end.
        """
        cfg = self.cfg
        cal_points = self._align_calendar_points()
        if len(cal_points) < 2:
            return  # nada para iterar

        # Percorre os pontos do calendário; em cada ponto, define fim do treino (train_end_anchor)
        for train_end_anchor in cal_points:
            # Define início do treino
            if cfg.expanding:
                train_start = cfg.data_start
            else:
                train_start = train_end_anchor - cfg.train_window

            train_end = train_end_anchor

            # Aplica embargo e janela de teste
            test_start = train_end + cfg.embargo
            test_end   = test_start + cfg.test_window

            # Quebra se sair do intervalo total
            if test_start > cfg.data_end:
                break
            if test_end > cfg.data_end:
                test_end = cfg.data_end

            # Valida limites mínimos de amostras (você pode trocar por contagem real após carregar dados)
            # Aqui fazemos uma checagem aproximada por tempo; a checagem real de "samples"
            # deve ser feita depois que você carregar os dados com seus índices/candles.
            if (train_end - train_start) < pd.Timedelta(days=1):  # sanity mínima de tempo
                continue
            if (test_end - test_start) < pd.Timedelta(days=1):
                continue

            yield WFWindow(train_start, train_end, test_start, test_end)

            # Avança pelo passo definido
            train_end_anchor_next = train_end_anchor + cfg.step
            # pula pontos do calendário até alcançar o anchor_next (mantendo alinhamento)
            while cal_points and cal_points[0] <= train_end_anchor_next:
                cal_points.pop(0)
            if not cal_points:
                break


# ======================
# FUNÇÕES AUXILIARES
# ======================
def count_indexed_rows(idx: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> int:
    """Conta linhas em um índice temporal no intervalo [start, end)."""
    # Assuma que seu DataFrame terá índice de tempo (DatetimeIndex).
    # Você vai usar isso após carregar dados.
    return int(((idx >= start) & (idx < end)).sum())


# =========================================================
# SCRIPT PRINCIPAL DE ORQUESTRAÇÃO (GERENCIADOR DE PASSES)
# =========================================================
def run_walk_forward(cfg: WFConfig) -> pd.DataFrame:
    """
    Gera janelas, carrega dados de cada janela, chama treino/validação/execução de teste e coleta métricas.
    Retorna um DataFrame consolidado com os resultados por passo.
    """
    windows = list(WindowFactory(cfg).generate())
    resultados: List[Dict[str, Any]] = []

    for step_i, win in enumerate(windows, start=1):
        print(f"\n=== Passo {step_i} ===")
        print(f"Treino: {win.train_start} → {win.train_end} | "
              f"Teste: {win.test_start} → {win.test_end}")

        # -------------------------
        # (1) CARREGAR DADOS
        # -------------------------
        # PLUGAR AQUI: sua função de carregamento, retornando DataFrame com índice de tempo.
        # Exemplo esperado:
        # df = carregar_dados(start=win.train_start, end=win.test_end)
        #   - Em geral, carregue um pouco além de 'train_end' para features que dependem de lags
        #     e para gerar sinais no início da janela de teste sem look-ahead.
        #
        # df: pd.DataFrame = carregar_dados(win.train_start, win.test_end)
        #
        # Se preferir, carregue tudo uma vez fora do loop e aqui só faça os .loc[...] pelas janelas.

        # Exemplo placeholder:
        df = pd.DataFrame()  # <<< substitua pelo seu carregamento

        # Checagem básica (se ainda não integrou o loader)
        if df.empty:
            print("⚠️  Dados não carregados (placeholder). Integre sua função `carregar_dados(...)` aqui.")
            continue

        # -------------------------
        # (2) SPLIT DO DATAFRAME
        # -------------------------
        # Corte pelas janelas (garantindo que o índice é DatetimeIndex)
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("O DataFrame de dados deve ter DatetimeIndex.")

        # (Opcional) Valide mínimo de amostras reais
        n_train = count_indexed_rows(df.index, win.train_start, win.train_end)
        n_test  = count_indexed_rows(df.index, win.test_start, win.test_end)
        if n_train < cfg.min_train_samples or n_test < cfg.min_test_samples:
            print(f"⛔ Poucos dados: train={n_train}, test={n_test}. Pulando passo.")
            continue

        df_train = df.loc[(df.index >= win.train_start) & (df.index < win.train_end)].copy()
        df_test  = df.loc[(df.index >= win.test_start)  & (df.index < win.test_end)].copy()

        # -------------------------
        # (3) FEATURE/ALVO
        # -------------------------
        # PLUGAR AQUI: sua preparação X, y; normalização por ATR; clipping; etc.
        # Exemplo esperado:
        # X_train, y_train, X_test, y_test = preparar_features_alvo(df_train, df_test)
        #
        # X_train, y_train, X_test, y_test = preparar_features_alvo(df_train, df_test)
        #
        # Placeholder:
        X_train = df_train  # substitua
        y_train = pd.Series(index=df_train.index, dtype=float)  # substitua
        X_test  = df_test   # substitua
        y_test  = pd.Series(index=df_test.index, dtype=float)   # substitua

        # -------------------------
        # (4) VALIDAÇÃO INTERNA (opcional – nested)
        # -------------------------
        # PLUGAR AQUI: seu loop interno (purged K-fold temporal) para seleção de cores, thresholds, etc.
        # Use apenas df_train / (X_train, y_train) e NUNCA olhe df_test aqui.
        # Exemplo esperado:
        # selecao = selecionar_cores_thresholds(X_train, y_train, n_splits=cfg.inner_splits, embargo=cfg.embargo)
        #
        selecao = None  # substitua quando integrar

        # -------------------------
        # (5) TREINAR MODELO NO TREINO
        # -------------------------
        # PLUGAR AQUI: sua função de treino (XGB), já com as escolhas da etapa interna, se houver.
        # Exemplo:
        # modelo = treinar_xgb(X_train, y_train, selecao=selecao)
        #
        modelo = None  # substitua

        # -------------------------
        # (6) GERAR SINAIS / AVALIAR NO TESTE
        # -------------------------
        # PLUGAR AQUI: sua função que simula PnL no teste (com custos/slippage, limite de posições, etc.)
        # Exemplo:
        # pnl, metrics = executar_validacao(modelo, X_test, y_test, selecao=selecao,
        #                                   limite_posicoes=10, custos=..., slippage=..., embargo=cfg.embargo)
        #
        pnl = np.nan
        metrics: Dict[str, Any] = {}  # substitua

        # -------------------------
        # (7) LOG RESULTADOS DO PASSO
        # -------------------------
        result = {
            "step": step_i,
            **win.as_dict(),
            "n_train": n_train,
            "n_test": n_test,
            "pnl": pnl,
            **metrics
        }
        resultados.append(result)

    # =========================
    # AGREGAÇÃO DOS RESULTADOS
    # =========================
    df_res = pd.DataFrame(resultados)
    if not df_res.empty:
        # Exemplo simples de agregação; ajuste às suas métricas (expectancy, PF, DD, etc.)
        resumo = {
            "steps": len(df_res),
            "pnl_sum": float(df_res["pnl"].sum(skipna=True)) if "pnl" in df_res else np.nan,
        }
        print("\n=== Resumo do Walk-Forward ===")
        print(resumo)
    else:
        print("\n⚠️ Nenhum resultado agregado. Verifique o carregamento de dados e cortes das janelas.")

    return df_res


# =====================
# EXEMPLO DE USO
# =====================
if __name__ == "__main__":
    # Defina seu intervalo total de dados
    DATA_START = pd.Timestamp("2023-01-01 00:00:00", tz=None)
    DATA_END   = pd.Timestamp("2024-12-31 23:59:59", tz=None)

    cfg = WFConfig(
        data_start=DATA_START,
        data_end=DATA_END,

        # Mês a mês (alinhado no começo do mês)
        calendar_step="MS",                 # "MS" | "M" | "1W" | "1D" | "4H" ...

        train_window=pd.DateOffset(months=6),
        test_window=pd.DateOffset(months=1),
        step=pd.DateOffset(months=1),

        expanding=False,                    # True = acumulando; False = rolling fixo
        embargo=pd.DateOffset(days=1),      # gap mínimo entre treino→teste
        inner_splits=0,                     # define >0 se for usar nested CV aqui

        min_train_samples=50,
        min_test_samples=30,
    )

    # Rode o gerenciador (integre suas funções nos pontos indicados)
    df_resultados = run_walk_forward(cfg)
    print(df_resultados)
    # df_resultados.to_csv("walk_forward_resultados.csv", index=False)