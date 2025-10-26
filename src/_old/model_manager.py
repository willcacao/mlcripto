# model_manager.py
# Gerenciador dinâmico de modelos para predições em tempo real

import json
import os
import glob
import numpy as np
import pandas as pd
import xgboost as xgb
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModeloInfo:
    """Informações sobre um modelo carregado"""
    nome: str
    core_inicial: str
    timestamp: str
    modelo: xgb.Booster
    metadados: dict
    score: float
    rank: int
    features: List[str]
    use_atr_target: bool
    atr_col: Optional[str]
    clip_atr: Optional[float]

class GerenciadorModelos:
    """
    Gerenciador dinâmico de modelos para predições em tempo real
    Permite carregar múltiplos modelos e fazer predições individuais
    """
    
    def __init__(self, modelos_dir: str = "modelos"):
        """
        Inicializa o gerenciador de modelos
        
        Args:
            modelos_dir: Diretório onde estão os modelos
        """
        self.modelos_dir = modelos_dir
        self.modelos_carregados: Dict[str, ModeloInfo] = {}
        self.cache_modelos = {}  # Cache para evitar recarregar modelos
        self.modelos_disponiveis = {}
        
        # Carregar lista de modelos disponíveis
        self._atualizar_modelos_disponiveis()
    
    def _atualizar_modelos_disponiveis(self):
        """Atualiza a lista de modelos disponíveis"""
        if not os.path.exists(self.modelos_dir):
            logger.warning(f"Diretório {self.modelos_dir} não encontrado")
            return
        
        # Buscar todas as pastas de timestamp
        timestamp_dirs = glob.glob(f"{self.modelos_dir}/*/")
        
        for timestamp_dir in timestamp_dirs:
            timestamp = os.path.basename(os.path.dirname(timestamp_dir))
            
            # Buscar arquivos de resumo
            resumo_files = glob.glob(f"{timestamp_dir}resumo_modelos.json")
            
            if resumo_files:
                try:
                    with open(resumo_files[0], 'r') as f:
                        resumo = json.load(f)
                    
                    self.modelos_disponiveis[timestamp] = {
                        'resumo': resumo,
                        'modelos': resumo.get('modelos', [])
                    }
                except Exception as e:
                    logger.error(f"Erro ao ler resumo de {timestamp}: {e}")
            else:
                # Se não há resumo, listar arquivos .json manualmente
                model_files = glob.glob(f"{timestamp_dir}model_core_*.json")
                modelos = []
                
                for model_file in model_files:
                    model_name = os.path.basename(model_file).replace('.json', '')
                    core_inicial = model_name.split('_')[2]
                    
                    modelos.append({
                        'core_inicial': core_inicial,
                        'model_path': model_file,
                        'meta_path': model_file.replace('.json', '.meta.json')
                    })
                
                self.modelos_disponiveis[timestamp] = {
                    'modelos': modelos
                }
    
    def listar_modelos_disponiveis(self) -> Dict[str, Any]:
        """Lista todos os modelos disponíveis"""
        return self.modelos_disponiveis
    
    def carregar_modelo(self, timestamp: str, rank: int = 0) -> Optional[str]:
        """
        Carrega um modelo específico na memória
        
        Args:
            timestamp: Timestamp do modelo
            rank: Rank do modelo (0 = melhor)
        
        Returns:
            Nome único do modelo carregado ou None se erro
        """
        if timestamp not in self.modelos_disponiveis:
            logger.error(f"Timestamp {timestamp} não encontrado")
            return None
        
        info = self.modelos_disponiveis[timestamp]
        
        if 'resumo' in info and info['resumo']['modelos']:
            # Modelo com resumo
            if rank >= len(info['resumo']['modelos']):
                logger.error(f"Rank {rank} não disponível para timestamp {timestamp}")
                return None
            
            modelo_info = info['resumo']['modelos'][rank]
            model_path = modelo_info['model_path']
            meta_path = modelo_info['meta_path']
            nome_modelo = f"{timestamp}_rank_{rank}"
            
        else:
            # Modelo sem resumo
            if rank >= len(info['modelos']):
                logger.error(f"Rank {rank} não disponível para timestamp {timestamp}")
                return None
            
            modelo_info = info['modelos'][rank]
            model_path = modelo_info['model_path']
            meta_path = modelo_info['meta_path']
            nome_modelo = f"{timestamp}_rank_{rank}"
        
        # Verificar se já está carregado
        if nome_modelo in self.modelos_carregados:
            logger.info(f"Modelo {nome_modelo} já está carregado")
            return nome_modelo
        
        try:
            # Carregar modelo
            bst = xgb.Booster()
            bst.load_model(model_path)
            
            # Carregar metadados
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            
            # Criar objeto ModeloInfo
            modelo_info_obj = ModeloInfo(
                nome=nome_modelo,
                core_inicial=meta.get('core_inicial', modelo_info.get('core_inicial', 'unknown')),
                timestamp=timestamp,
                modelo=bst,
                metadados=meta,
                score=meta.get('score', modelo_info.get('score', 0.0)),
                rank=rank,
                features=meta.get('features', []),
                use_atr_target=meta.get('use_atr_target', False),
                atr_col=meta.get('atr_col'),
                clip_atr=meta.get('clip_atr')
            )
            
            self.modelos_carregados[nome_modelo] = modelo_info_obj
            logger.info(f"✅ Modelo {nome_modelo} carregado com sucesso")
            
            return nome_modelo
            
        except Exception as e:
            logger.error(f"Erro ao carregar modelo {nome_modelo}: {e}")
            return None
    
    def carregar_melhores_modelos(self, n_modelos: int = 5) -> List[str]:
        """
        Carrega os N melhores modelos disponíveis
        
        Args:
            n_modelos: Número de modelos para carregar
        
        Returns:
            Lista com nomes dos modelos carregados
        """
        modelos_carregados = []
        
        # Ordenar timestamps por data (mais recente primeiro)
        timestamps_ordenados = sorted(self.modelos_disponiveis.keys(), reverse=True)
        
        for timestamp in timestamps_ordenados:
            if len(modelos_carregados) >= n_modelos:
                break
                
            info = self.modelos_disponiveis[timestamp]
            
            if 'resumo' in info and info['resumo']['modelos']:
                # Carregar modelos com resumo
                for rank in range(min(len(info['resumo']['modelos']), n_modelos - len(modelos_carregados))):
                    nome_modelo = self.carregar_modelo(timestamp, rank)
                    if nome_modelo:
                        modelos_carregados.append(nome_modelo)
            else:
                # Carregar modelos sem resumo
                for rank in range(min(len(info['modelos']), n_modelos - len(modelos_carregados))):
                    nome_modelo = self.carregar_modelo(timestamp, rank)
                    if nome_modelo:
                        modelos_carregados.append(nome_modelo)
        
        logger.info(f"Carregados {len(modelos_carregados)} modelos")
        return modelos_carregados
    
    def preparar_dados_trade(self, dados_trade: Dict[str, Any], features_modelo: List[str]) -> pd.DataFrame:
        """
        Prepara dados de um trade individual para predição
        
        Args:
            dados_trade: Dicionário com dados do trade
            features_modelo: Lista de features necessárias
        
        Returns:
            DataFrame preparado para predição
        """
        # Converter para DataFrame se necessário
        if isinstance(dados_trade, dict):
            df = pd.DataFrame([dados_trade])
        else:
            df = pd.DataFrame(dados_trade)
        
        # Verificar se todas as features estão disponíveis
        features_faltantes = [f for f in features_modelo if f not in df.columns]
        if features_faltantes:
            raise ValueError(f"Features faltantes: {features_faltantes}")
        
        # Selecionar apenas as features necessárias
        X = df[features_modelo]
        
        return X
    
    def predizer_trade(self, nome_modelo: str, dados_trade: Dict[str, Any]) -> Dict[str, Any]:
        """
        Faz predição para um trade individual usando um modelo específico
        
        Args:
            nome_modelo: Nome do modelo carregado
            dados_trade: Dados do trade para predição
        
        Returns:
            Dicionário com resultado da predição
        """
        if nome_modelo not in self.modelos_carregados:
            raise ValueError(f"Modelo {nome_modelo} não está carregado")
        
        modelo_info = self.modelos_carregados[nome_modelo]
        
        try:
            # Preparar dados
            X = self.preparar_dados_trade(dados_trade, modelo_info.features)
            
            # Fazer predição
            dtest = xgb.DMatrix(X.values)
            predicao_raw = modelo_info.modelo.predict(dtest)[0]  # Pegar apenas o primeiro valor
            
            # Aplicar normalização ATR se necessário
            predicao_final = predicao_raw
            if modelo_info.use_atr_target and modelo_info.atr_col and modelo_info.atr_col in dados_trade:
                atr_value = dados_trade[modelo_info.atr_col]
                predicao_final = predicao_raw * atr_value
                
                # Aplicar clipping se especificado
                if modelo_info.clip_atr is not None:
                    predicao_final = np.clip(predicao_final, -modelo_info.clip_atr * atr_value, modelo_info.clip_atr * atr_value)
            
            return {
                'modelo': nome_modelo,
                'core_inicial': modelo_info.core_inicial,
                'timestamp': modelo_info.timestamp,
                'rank': modelo_info.rank,
                'score': modelo_info.score,
                'predicao_raw': float(predicao_raw),
                'predicao_final': float(predicao_final),
                'features_utilizadas': modelo_info.features,
                'use_atr_target': modelo_info.use_atr_target,
                'atr_col': modelo_info.atr_col,
                'clip_atr': modelo_info.clip_atr
            }
            
        except Exception as e:
            logger.error(f"Erro na predição do modelo {nome_modelo}: {e}")
            return {
                'modelo': nome_modelo,
                'erro': str(e),
                'predicao_final': None
            }
    
    def predizer_trade_multiplos_modelos(self, dados_trade: Dict[str, Any], 
                                       nomes_modelos: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Faz predição para um trade usando múltiplos modelos
        
        Args:
            dados_trade: Dados do trade para predição
            nomes_modelos: Lista de nomes dos modelos (se None, usa todos os carregados)
        
        Returns:
            Lista com resultados de predição de todos os modelos
        """
        if nomes_modelos is None:
            nomes_modelos = list(self.modelos_carregados.keys())
        
        resultados = []
        
        for nome_modelo in nomes_modelos:
            resultado = self.predizer_trade(nome_modelo, dados_trade)
            resultados.append(resultado)
        
        return resultados
    
    def predizer_trade_consenso(self, dados_trade: Dict[str, Any], 
                              nomes_modelos: Optional[List[str]] = None,
                              metodo_consenso: str = 'media') -> Dict[str, Any]:
        """
        Faz predição usando consenso de múltiplos modelos
        
        Args:
            dados_trade: Dados do trade para predição
            nomes_modelos: Lista de nomes dos modelos
            metodo_consenso: 'media', 'mediana', 'peso_score'
        
        Returns:
            Resultado do consenso
        """
        predicoes = self.predizer_trade_multiplos_modelos(dados_trade, nomes_modelos)
        
        # Filtrar predições válidas
        predicoes_validas = [p for p in predicoes if 'erro' not in p and p['predicao_final'] is not None]
        
        if not predicoes_validas:
            return {
                'erro': 'Nenhuma predição válida',
                'predicoes_individuals': predicoes
            }
        
        valores = [p['predicao_final'] for p in predicoes_validas]
        scores = [p['score'] for p in predicoes_validas]
        
        if metodo_consenso == 'media':
            predicao_consenso = np.mean(valores)
        elif metodo_consenso == 'mediana':
            predicao_consenso = np.median(valores)
        elif metodo_consenso == 'peso_score':
            # Peso baseado no score (quanto maior o score, maior o peso)
            pesos = np.array(scores) / np.sum(scores)
            predicao_consenso = np.average(valores, weights=pesos)
        else:
            raise ValueError(f"Método de consenso '{metodo_consenso}' não reconhecido")
        
        return {
            'predicao_consenso': float(predicao_consenso),
            'metodo_consenso': metodo_consenso,
            'num_modelos': len(predicoes_validas),
            'desvio_padrao': float(np.std(valores)),
            'predicoes_individuals': predicoes_validas,
            'estatisticas': {
                'min': float(np.min(valores)),
                'max': float(np.max(valores)),
                'media': float(np.mean(valores)),
                'mediana': float(np.median(valores))
            }
        }
    
    def descarregar_modelo(self, nome_modelo: str) -> bool:
        """
        Remove um modelo da memória
        
        Args:
            nome_modelo: Nome do modelo para descarregar
        
        Returns:
            True se descarregado com sucesso
        """
        if nome_modelo in self.modelos_carregados:
            del self.modelos_carregados[nome_modelo]
            logger.info(f"Modelo {nome_modelo} descarregado")
            return True
        return False
    
    def limpar_cache(self):
        """Remove todos os modelos da memória"""
        self.modelos_carregados.clear()
        logger.info("Cache de modelos limpo")
    
    def listar_modelos_carregados(self) -> List[Dict[str, Any]]:
        """Lista informações sobre os modelos carregados"""
        return [
            {
                'nome': info.nome,
                'core_inicial': info.core_inicial,
                'timestamp': info.timestamp,
                'rank': info.rank,
                'score': info.score,
                'features_count': len(info.features),
                'use_atr_target': info.use_atr_target
            }
            for info in self.modelos_carregados.values()
        ]
    
    def obter_info_modelo(self, nome_modelo: str) -> Optional[Dict[str, Any]]:
        """Obtém informações detalhadas de um modelo"""
        if nome_modelo not in self.modelos_carregados:
            return None
        
        info = self.modelos_carregados[nome_modelo]
        return {
            'nome': info.nome,
            'core_inicial': info.core_inicial,
            'timestamp': info.timestamp,
            'rank': info.rank,
            'score': info.score,
            'features': info.features,
            'use_atr_target': info.use_atr_target,
            'atr_col': info.atr_col,
            'clip_atr': info.clip_atr,
            'metadados_completos': info.metadados
        }

# ===========================
# Exemplo de uso
# ===========================

if __name__ == "__main__":
    # Criar gerenciador
    gerenciador = GerenciadorModelos()
    
    # Listar modelos disponíveis
    print("🔍 Modelos disponíveis:")
    modelos_disponiveis = gerenciador.listar_modelos_disponiveis()
    
    if not modelos_disponiveis:
        print("❌ Nenhum modelo encontrado!")
        exit()
    
    # Carregar os 3 melhores modelos
    print("\n🔧 Carregando 3 melhores modelos...")
    modelos_carregados = gerenciador.carregar_melhores_modelos(3)
    
    if not modelos_carregados:
        print("❌ Nenhum modelo foi carregado!")
        exit()
    
    print(f"✅ Modelos carregados: {modelos_carregados}")
    
    # Exemplo de dados de trade
    dados_trade_exemplo = {
        'rsi_14': 65.5,
        'rsi_21': 58.2,
        'macd': 0.15,
        'macd_signal': 0.12,
        'bb_upper': 1.0250,
        'bb_lower': 1.0150,
        'bb_middle': 1.0200,
        'atr_14': 0.0025,  # Se o modelo usar ATR
        'volume': 1000000,
        'price': 1.0200
    }
    
    # Fazer predição com um modelo específico
    print(f"\n🎯 Predição com modelo {modelos_carregados[0]}:")
    resultado = gerenciador.predizer_trade(modelos_carregados[0], dados_trade_exemplo)
    print(f"Predição: {resultado['predicao_final']:.6f}")
    print(f"Score do modelo: {resultado['score']:.6f}")
    
    # Fazer predição com consenso de todos os modelos
    print(f"\n🤝 Predição com consenso de {len(modelos_carregados)} modelos:")
    consenso = gerenciador.predizer_trade_consenso(dados_trade_exemplo, metodo_consenso='peso_score')
    print(f"Predição consenso: {consenso['predicao_consenso']:.6f}")
    print(f"Desvio padrão: {consenso['desvio_padrao']:.6f}")
    print(f"Estatísticas: {consenso['estatisticas']}")
    
    # Listar modelos carregados
    print(f"\n📋 Modelos carregados:")
    for info in gerenciador.listar_modelos_carregados():
        print(f"  - {info['nome']}: {info['core_inicial']} (Score: {info['score']:.6f})")
