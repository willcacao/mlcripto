"""
Testes para o módulo main
"""

import pytest
import sys
import os

# Adiciona o diretório src ao path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from main import main

def test_main_function():
    """Testa se a função main executa sem erros"""
    try:
        main()
        assert True  # Se chegou até aqui, não houve exceção
    except Exception as e:
        pytest.fail(f"Função main falhou com erro: {e}")

def test_main_import():
    """Testa se o módulo main pode ser importado"""
    try:
        import main
        assert True
    except ImportError as e:
        pytest.fail(f"Falha ao importar main: {e}") 