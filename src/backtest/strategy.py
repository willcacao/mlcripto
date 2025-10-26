from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from .trade_simulator import TradeSimulator
from .metrics_calculator import MetricsCalculator
from .strategy_core import validate_strategy


@dataclass
class StrategyConfig:
    """Configuração de uma estratégia individual"""
    id: str
    numero_maximo_pares: int
    saldo_inicial: float
    taxa_padrao: float
    parametros: Dict[str, Any]


class Strategy:
    """
    Representa uma estratégia individual com seu próprio simulador e métricas
    """
    
    def __init__(self, strategy_id: str, config: Dict[str, Any], dir_model: str, tipo: int, config_global: dict = None):
        self.id = strategy_id
        self.config = StrategyConfig(
            id=strategy_id,
            numero_maximo_pares=config["config"]["numeroMaximoPares"],
            saldo_inicial=config["config"]["saldoInicial"],
            taxa_padrao=config["config"]["taxaPadrao"],
            parametros=config["parametros"]
        )
        self.dir_model = dir_model
        self.tipo = tipo
        self.config_global = config_global
        
        # Simulador próprio para esta estratégia
        self.simulator = TradeSimulator(
            trades=[],  # Será preenchido durante a execução
            saldo_inicial=self.config.saldo_inicial,
            numero_maximo_posicoes_abertas=self.config.numero_maximo_pares,
            taxa_padrao=self.config.taxa_padrao,
            entry_strategy="custom"  # Usa validação customizada
        )
        
        # Métricas próprias
        self.metrics_calculator = None
        self.resultado_final = None
    
    def validate_trade(self, trade: Dict[str, Any]) -> tuple[bool, str]:
        """
        Valida se um trade atende aos parâmetros da estratégia
        Usa a função do strategy_core
        """
        return validate_strategy(trade, self.config.parametros, self.dir_model, self.tipo)
    
    def execute_trade(self, trade: Dict[str, Any]) -> bool:
        """
        Executa um trade se aprovado pela validação
        """
        pode_entrar, motivo = self.validate_trade(trade)

        if not pode_entrar:
            return False
        
        # Adiciona o trade ao simulador da estratégia
        self.simulator.trades_originais.append(trade)
        return True
    
    def finalize(self) -> Dict[str, Any]:
        """
        Finaliza a estratégia e calcula as métricas
        """
        # Executa a simulação
        resultado = self.simulator.simulate()
        
        # Calcula as métricas
        self.metrics_calculator = MetricsCalculator(
            historico_operacoes=resultado["historico_operacoes"],
            saldo_inicial=resultado["saldo_inicial"],
            numero_maximo_posicoes_abertas=resultado["numero_maximo_posicoes_abertas"],
        )
        
        metrics = self.metrics_calculator.calculate()
        
        # Converte para dicionário
        self.resultado_final = {
            "id": self.id,
            "config": {
                "numero_maximo_pares": self.config.numero_maximo_pares,
                "saldo_inicial": self.config.saldo_inicial,
                "taxa_padrao": self.config.taxa_padrao
            },
            "parametros": self.config.parametros,
            "resultado_simulacao": resultado,
            "metricas": metrics.__dict__
        }
        
        return self.resultado_final
    
    def get_summary(self, metricas_adicionais) -> Dict[str, Any]:
        """
        Retorna um resumo das métricas principais
        """
        if not self.resultado_final:
            return {}

        self.resultado_final["metricas"].update(metricas_adicionais)
        metrics = self.resultado_final["metricas"]


        return {
            "id": self.id,
            "saldo_final": metrics.get("saldo_final", 0),
            "rentabilidade": metrics.get("rentabilidade", 0),
            "win_rate": metrics.get("win_rate", 0),
            "total_operacoes": metrics.get("total_operacoes", 0),
            "lucro_total": metrics.get("lucro_total", 0),
            "perda_total": metrics.get("perda_total", 0),
            "expectancy": metrics.get("expectancy", 0),
            "profit_factor": metrics.get("profit_factor", 0),
            "total_operacoes": metrics.get("total_operacoes", 0),
            "operacoes_com_lucro": metrics.get("operacoes_com_lucro", 0),
            "operacoes_com_prejuizo": metrics.get("operacoes_com_prejuizo", 0),
            "rmse": metrics.get("rmse", 0),
            "trades": metrics.get("trades", 0),
            "acertos": metrics.get("acertos", 0),
            "erros": metrics.get("erros", 0),
            "taxa_acerto": metrics.get("taxa_acerto", 0),
            "lucro_global": metrics.get("lucro_global", 0),
            "perda_global": metrics.get("perda_global", 0)
        }
