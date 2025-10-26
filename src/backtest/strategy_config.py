"""
Configuração das estratégias de trading
Posteriormente este arquivo pode ser dinâmico
"""

STRATEGY_CONFIG = {
    "estrategia_001": {
        "on": True,
        "config": {
            "numeroMaximoPares": 3,
            "saldoInicial": 1000,
            "taxaPadrao": 0.001
        },
        "parametros": {
            "corte": { "min": 0 },
        }
    },
    "estrategia_002": {
        "on": False,
        "config": {
            "numeroMaximoPares": 5,
            "saldoInicial": 1000,
            "taxaPadrao": 0.001
        },
        "parametros": {
            "corte": { "min": 0 },
        }
    },
    "estrategia_003": {
        "on": False,
        "config": {
            "numeroMaximoPares": 10,
            "saldoInicial": 1000,
            "taxaPadrao": 0.001
        },
        "parametros": {
            "corte": { "min": 0 },
        }
    }
}

# Exporta a configuração
__all__ = ["STRATEGY_CONFIG"]
