from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class Summary:
    saldo_inicial: float
    saldo_final: float
    resultado_liquido: float
    rentabilidade: float
    total_operacoes: int
    operacoes_com_lucro: int
    operacoes_com_prejuizo: int
    win_rate: float
    avg_win: float
    avg_loss: float
    expectancy: float
    profit_factor: float
    drawdown: float
    lucro_total: float
    perda_total: float
    taxas_total: float
    media_rentabilidade: float
    melhor_trade: Optional[Dict[str, Any]]
    pior_trade: Optional[Dict[str, Any]]
    numero_maximo_posicoes_abertas: int


class MetricsCalculator:
    """
    Calcula métricas a partir do histórico de operações produzido pelo simulador.

    Espera uma lista de operações no formato emitido por TradeSimulator (campos mínimos):
      - net_pnl, porcentagem_variacao, saldo_apos, valor_investido, symbol
    """

    def __init__(
        self,
        *,
        historico_operacoes: List[Dict[str, Any]],
        saldo_inicial: float,
        numero_maximo_posicoes_abertas: int,
    ) -> None:
        self.historico_operacoes = historico_operacoes or []
        self.saldo_inicial = float(saldo_inicial)
        self.numero_maximo = int(numero_maximo_posicoes_abertas)

        self.saldo_final = (
            float(self.historico_operacoes[-1]["saldo_apos"]) if self.historico_operacoes else self.saldo_inicial
        )

    # ---------------------------- API pública ---------------------------- #
    def calculate(self) -> Summary:
        vendas_realizadas = self.historico_operacoes
        vendas_com_lucro = [op for op in vendas_realizadas if op.get("net_pnl", 0) > 0]
        vendas_com_prejuizo = [op for op in vendas_realizadas if op.get("net_pnl", 0) <= 0]

        win_rate_pct = (len(vendas_com_lucro) / len(vendas_realizadas) * 100.0) if vendas_realizadas else 0.0

        avg_win = (
            sum(op.get("net_pnl", 0.0) for op in vendas_com_lucro) / len(vendas_com_lucro)
            if vendas_com_lucro
            else 0.0
        )
        avg_loss = (
            sum(op.get("net_pnl", 0.0) for op in vendas_com_prejuizo) / len(vendas_com_prejuizo)
            if vendas_com_prejuizo
            else 0.0
        )

        resultado_liquido = self.saldo_final - self.saldo_inicial
        rentabilidade = (resultado_liquido / self.saldo_inicial * 100.0) if self.saldo_inicial else 0.0

        lucro_total = sum(op.get("net_pnl", 0.0) for op in vendas_realizadas if op.get("net_pnl", 0.0) > 0)
        perda_total_neg = sum(op.get("net_pnl", 0.0) for op in vendas_realizadas if op.get("net_pnl", 0.0) <= 0)
        perda_total_abs = abs(perda_total_neg)

        expectancy = self._calculate_expectancy(win_rate_pct / 100.0, avg_win, avg_loss)
        profit_factor = self._calculate_profit_factor(lucro_total, perda_total_neg)
        drawdown = self._calcular_max_drawdown()

        soma_variacoes = sum(op.get("porcentagem_variacao", 0.0) for op in vendas_realizadas)
        media_rentabilidade = (soma_variacoes / len(vendas_realizadas)) if vendas_realizadas else 0.0

        melhor = self._get_melhor_trade()
        pior = self._get_pior_trade()

        taxas_total = sum(op.get("taxa_total", 0.0) for op in vendas_realizadas)

        return Summary(
            saldo_inicial=round(self.saldo_inicial, 2),
            saldo_final=round(self.saldo_final, 2),
            resultado_liquido=round(resultado_liquido, 2),
            rentabilidade=round(rentabilidade, 2),
            total_operacoes=len(vendas_realizadas),
            operacoes_com_lucro=len(vendas_com_lucro),
            operacoes_com_prejuizo=len(vendas_com_prejuizo),
            win_rate=round(win_rate_pct, 2),
            avg_win=round(avg_win, 2),
            avg_loss=round(avg_loss, 2),
            expectancy=round(expectancy, 2),
            profit_factor=round(profit_factor, 2),
            drawdown=round(drawdown, 2),
            lucro_total=round(lucro_total, 2),
            perda_total=round(perda_total_abs, 2),
            taxas_total=round(taxas_total, 2),
            media_rentabilidade=round(media_rentabilidade, 2),
            melhor_trade=melhor,
            pior_trade=pior,
            numero_maximo_posicoes_abertas=self.numero_maximo,
        )

    # ---------------------------- Métodos auxiliares ---------------------------- #
    @staticmethod
    def _calculate_expectancy(win_rate: float, avg_win: float, avg_loss: float) -> float:
        if win_rate < 0 or win_rate > 1:
            return 0.0
        loss_rate = 1.0 - win_rate
        return win_rate * avg_win + loss_rate * avg_loss

    @staticmethod
    def _calculate_profit_factor(total_profit: float, total_loss_negativo: float) -> float:
        abs_loss = abs(total_loss_negativo)
        if abs_loss == 0:
            return 999.99 if total_profit > 0 else 0.0
        return total_profit / abs_loss

    def _calcular_max_drawdown(self) -> float:
        max_value = self.saldo_inicial
        max_drawdown = 0.0
        for op in self.historico_operacoes:
            saldo = float(op.get("saldo_apos", max_value))
            if saldo > max_value:
                max_value = saldo
            drawdown = ((max_value - saldo) / max_value * 100.0) if max_value else 0.0
            if drawdown > max_drawdown:
                max_drawdown = drawdown
        return max_drawdown

    def _get_melhor_trade(self) -> Optional[Dict[str, Any]]:
        if not self.historico_operacoes:
            return None
        melhor = max(self.historico_operacoes, key=lambda op: op.get("net_pnl", float("-inf")))
        return {
            "symbol": melhor.get("symbol"),
            "lucro": round(float(melhor.get("net_pnl", 0.0)), 2),
            "variacao": float(melhor.get("porcentagem_variacao", 0.0)),
            "valor_investido": float(melhor.get("valor_investido", 0.0)),
        }

    def _get_pior_trade(self) -> Optional[Dict[str, Any]]:
        if not self.historico_operacoes:
            return None
        pior = min(self.historico_operacoes, key=lambda op: op.get("net_pnl", float("inf")))
        return {
            "symbol": pior.get("symbol"),
            "lucro": round(float(pior.get("net_pnl", 0.0)), 2),
            "variacao": float(pior.get("porcentagem_variacao", 0.0)),
            "valor_investido": float(pior.get("valor_investido", 0.0)),
        }


__all__ = ["MetricsCalculator", "Summary"]


