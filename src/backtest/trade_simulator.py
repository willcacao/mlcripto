from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Operation:
    symbol: str
    timestamp_entrada: int
    timestamp_saida: int
    valor_investido: float
    preco_entrada: float
    preco_saida: float
    porcentagem_variacao: float
    gross_pnl: float
    retorno_bruto: float
    taxa_entrada: float
    taxa_saida: float
    taxa_total: float
    net_pnl: float
    saldo_apos: float
    entrada: Dict[str, Any]
    saida: Dict[str, Any]


class TradeSimulator:
    """
    Simulador temporal de execução de trades com controle de posições simultâneas e
    estratégia de alocação configurável.

    Entrada de trades esperada (campos obrigatórios):
    - trade["symbol"]: str
    - trade["entrada"]["timestamp"]: int
    - trade["saida"]["timestamp"]: int
    - trade["precoCompra"]: float
    - trade["precoVenda"]: float
    - trade["porcentagemVariacao"]: float

    A chave única da posição pode ser configurada via position_key_fn.
    Por padrão, usa "{symbol}#{entrada.timestamp}" para permitir múltiplas posições do mesmo symbol.
    """

    def __init__(
        self,
        *,
        trades: List[Dict[str, Any]],
        saldo_inicial: float,
        numero_maximo_posicoes_abertas: int,
        taxa_padrao: float,
        allocation_strategy: Optional[
            Callable[[float, int, Dict[str, Any], Dict[str, Any]], float]
        ] = None,
        position_key_fn: Optional[Callable[[Dict[str, Any]], str]] = None,
        entry_strategy: str = "custom",
    ) -> None:
        self.trades_originais: List[Dict[str, Any]] = trades or []
        self.saldo_inicial: float = float(saldo_inicial)
        self.numero_maximo: int = max(1, int(numero_maximo_posicoes_abertas))
        self.taxa_padrao: float = float(taxa_padrao)

        self.allocation_strategy = allocation_strategy or self._default_allocation
        self.position_key_fn = position_key_fn or self._default_position_key
        self.entry_strategy = entry_strategy

        # Estado
        self._reset_state()

    # ---------------------------- API pública ---------------------------- #
    def simulate(self) -> Dict[str, Any]:
        self._reset_state()

        trades_validos = [t for t in self.trades_originais if self._is_valid_trade(t)]
        trades_ordenados = sorted(
            trades_validos, key=lambda t: int(t["entrada"]["timestamp"])
        )

        for trade in trades_ordenados:
            timestamp_atual = int(trade["entrada"]["timestamp"])

            # 1) Processa saídas vencidas até este timestamp
            self._processar_saidas(timestamp_atual)

            # 2) Tenta abrir nova posição
            if self._pode_abrir_posicao():
                opened, motivo = self._abrir_posicao(trade)
                if not opened:
                    self.trades_ignorados.append({"trade": trade, "motivo": motivo})
            else:
                self.trades_ignorados.append(
                    {"trade": trade, "motivo": "Posições máximas atingidas"}
                )

            # 3) Snapshot do saldo
            self.historico_saldo.append(
                {
                    "timestamp": timestamp_atual,
                    "saldo": self.saldo_atual,
                    "posicoes_abertas": len(self.posicoes_abertas),
                }
            )

        # Processa saídas pendentes após último trade
        self._processar_saidas_pendentes()

        return {
            "trades_executados": self.trades_executados,
            "trades_ignorados": self.trades_ignorados,
            "historico_saldo": self.historico_saldo,
            "historico_operacoes": [op.__dict__ for op in self.historico_operacoes],
            "saldo_inicial": self.saldo_inicial,
            "saldo_final": self.saldo_atual,
            "taxas_total": self.taxas_total,
            "lucro_total": self.lucro_total,
            "perda_total": self.perda_total,
            "numero_transacoes": self.numero_transacoes,
            "numero_maximo_posicoes_abertas": self.numero_maximo,
        }

    # ----------------------- Estratégias configuráveis ----------------------- #
    def _default_allocation(
        self,
        saldo_atual: float,
        numero_maximo: int,
        posicoes_abertas: Dict[str, Any],
        trade: Dict[str, Any],
    ) -> float:
        posicoes_disponiveis = max(1, numero_maximo - len(posicoes_abertas))
        valor_por_slot = saldo_atual / posicoes_disponiveis
        return round(valor_por_slot, 2)

    def _default_position_key(self, trade: Dict[str, Any]) -> str:
        symbol = str(trade.get("symbol", "?"))
        ts = int(trade.get("entrada", {}).get("timestamp", 0))
        return f"{symbol}#{ts}"

    # ---------------------------- Lógica interna ---------------------------- #
    def _reset_state(self) -> None:
        self.saldo_atual: float = float(self.saldo_inicial)
        self.posicoes_abertas: Dict[str, Dict[str, Any]] = {}
        self.historico_operacoes: List[Operation] = []
        self.historico_saldo: List[Dict[str, Any]] = []
        self.trades_executados: List[Dict[str, Any]] = []
        self.trades_ignorados: List[Dict[str, Any]] = []
        self.lucro_total: float = 0.0
        self.perda_total: float = 0.0  # negativo acumulado
        self.taxas_total: float = 0.0
        self.numero_transacoes: int = 0

    def _is_valid_trade(self, trade: Dict[str, Any]) -> bool:
        try:
            _ = int(trade["entrada"]["timestamp"])  # noqa: F841
            _ = int(trade["saida"]["timestamp"])  # noqa: F841
            return True
        except Exception:
            return False

    def _pode_abrir_posicao(self) -> bool:
        return len(self.posicoes_abertas) < self.numero_maximo and self.saldo_atual > 0

    def _abrir_posicao(self, trade: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        # Para o novo sistema, a validação é feita externamente
        # Aqui apenas executa o trade se ele foi aprovado
        
        valor_investimento = float(
            self.allocation_strategy(
                self.saldo_atual, self.numero_maximo, self.posicoes_abertas, trade
            )
        )

        if valor_investimento <= 0:
            return False, "Saldo insuficiente"

        position_key = self.position_key_fn(trade)
        if position_key in self.posicoes_abertas:
            return False, f"Chave de posição já existente: {position_key}"

        self.posicoes_abertas[position_key] = {
            "trade": trade,
            "valor_investido": valor_investimento,
            "timestamp_abertura": int(trade["entrada"]["timestamp"]),
        }
        self.saldo_atual -= valor_investimento
        self.trades_executados.append(trade)
        return True, None

    def _processar_saidas(self, timestamp_atual: int) -> None:
        fechar: List[str] = []
        for key, posicao in self.posicoes_abertas.items():
            saida_ts = int(posicao["trade"]["saida"]["timestamp"])
            if saida_ts <= timestamp_atual:
                fechar.append(key)

        for key in fechar:
            self._fechar_posicao(key)

    def _processar_saidas_pendentes(self) -> None:
        for key in list(self.posicoes_abertas.keys()):
            self._fechar_posicao(key)

    def _fechar_posicao(self, position_key: str) -> Optional[Operation]:
        posicao = self.posicoes_abertas.pop(position_key, None)
        if not posicao:
            return None

        trade = posicao["trade"]
        valor_investido = float(posicao["valor_investido"])

        (
            preco_entrada,
            preco_saida,
            porcentagem_variacao,
            gross_pnl,
            retorno_bruto,
            taxa_entrada,
            taxa_saida,
            taxa_total,
            net_pnl,
        ) = self._calcular_resultado_trade(trade, valor_investido)

        # Atualiza saldo e métricas acumuladas
        self.saldo_atual += retorno_bruto - taxa_total
        self.taxas_total += taxa_total
        self.numero_transacoes += 1
        if net_pnl > 0:
            self.lucro_total += net_pnl
        else:
            self.perda_total += net_pnl  # mantém negativo

        symbol = str(trade.get("symbol", "?"))
        operacao = Operation(
            symbol=symbol,
            timestamp_entrada=int(trade["entrada"]["timestamp"]),
            timestamp_saida=int(trade["saida"]["timestamp"]),
            valor_investido=valor_investido,
            preco_entrada=preco_entrada,
            preco_saida=preco_saida,
            porcentagem_variacao=porcentagem_variacao,
            gross_pnl=gross_pnl,
            retorno_bruto=retorno_bruto,
            taxa_entrada=taxa_entrada,
            taxa_saida=taxa_saida,
            taxa_total=taxa_total,
            net_pnl=net_pnl,
            saldo_apos=self.saldo_atual,
            entrada=trade.get("entrada", {}),
            saida=trade.get("saida", {}),
        )

        self.historico_operacoes.append(operacao)
        return operacao

    def _calcular_resultado_trade(
        self, trade: Dict[str, Any], valor_investido: float
    ) -> Tuple[float, float, float, float, float, float, float, float, float]:
        # Usa apenas precoCompra, precoVenda e porcentagemVariacao
        preco_entrada = float(trade.get("precoCompra", 0))
        preco_saida = float(trade.get("precoVenda", 0))
        porcentagem_variacao = float(trade.get("porcentagemVariacao", 0))

        # Validação dos campos obrigatórios
        if preco_entrada == 0 or preco_saida == 0:
            raise ValueError(f"Campos 'precoCompra' e 'precoVenda' são obrigatórios. Trade: {trade.get('symbol', '?')}")
        
        # Aceita qualquer valor de porcentagemVariacao, mesmo 0
        # O campo já está presente no arquivo, então é válido

        gross_pnl = (valor_investido * porcentagem_variacao) / 100.0
        retorno_bruto = valor_investido + gross_pnl

        taxa_entrada = valor_investido * self.taxa_padrao
        taxa_saida = retorno_bruto * self.taxa_padrao
        taxa_total = taxa_entrada + taxa_saida

        net_pnl = gross_pnl - taxa_total

        return (
            preco_entrada,
            preco_saida,
            porcentagem_variacao,
            gross_pnl,
            retorno_bruto,
            taxa_entrada,
            taxa_saida,
            taxa_total,
            net_pnl,
        )




__all__ = ["TradeSimulator", "Operation"]


