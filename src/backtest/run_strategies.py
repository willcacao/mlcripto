import json
from .strategy_manager import StrategyManager
import sys
import warnings

def print_dots(text='Carregando', count=0, max_dots=100, fill_char='.', extra=''):
    if max_dots <= 0: max_dots = 1
    count = min(max(count, 0), max_dots)
    dots = fill_char * count + ' ' * (max_dots - count)
    sys.stdout.write(f'\r\t{text} {int(100*count/max_dots):3d}% {dots} {extra}')
    sys.stdout.flush()
    if count == max_dots:
        sys.stdout.write('\n'); sys.stdout.flush()

def run_strategies(trades: list, strategies_config: dict = None, dir_model: str = None, tipo: int = None, config: dict = None) -> dict:
    """
    Executa todas as estratégias configuradas
    
    Args:
        trades: Lista de trades para processar
        strategies_config: Configuração das estratégias (opcional)
        
    Returns:
        dict: Resultados de todas as estratégias
    """
    print("🚀 INICIANDO EXECUÇÃO DE MÚLTIPLAS ESTRATÉGIAS")
    print("="*60)
    
    # 1. Carrega o gerenciador de estratégias
    manager = StrategyManager(strategies_config,dir_model,tipo,config)

    
    if not manager.active_strategies:
        print("❌ Nenhuma estratégia ativa encontrada!")
        return {}
    
    print(f"✅ {len(trades)} trades recebidos para processamento")
    
    # 2. Processa cada trade em todas as estratégias
    print(f"\n🔄 Processando {len(trades)} trades em {len(manager.active_strategies)} estratégias...")
    
    trades_processados = 0
    trades_executados_total = 0
    count = 0
    trades_acerto = 0
    trades_erro = 0
    lucro_total = 0
    perda_total = 0
    trades_win = 0
    trades_win_total = sum(1 for trade in trades if trade.get('porcentagemVariacao', 0) > 0)
    trades_loss = 0
    trades_loss_total = sum(1 for trade in trades if trade.get('porcentagemVariacao', 0) < 0)
    trades_neutral = 0
    trades_neutral_total = sum(1 for trade in trades if trade.get('porcentagemVariacao', 0) == 0)
    lucro = 0
    for i, trade in enumerate(trades, 1):
        count += 1
        bar_width = 50
        scaled = int(i * bar_width / len(trades))
        print_dots('▶️ ', count=scaled, max_dots=bar_width, extra=f"{i} / {len(trades)}")

        # Processa o trade em todas as estratégias
        results = manager.process_trade(trade)
        
        # Conta execuções
        executados = sum(results.values())
        trades_executados_total += executados
        
        if executados > 0:
            trades_processados += 1
            # print(f"📊 Trade {i}/{len(trades)}: {executados} estratégias executaram")
        
        # Progresso a cada 1000 trades
        # if i % 1000 == 0:
        #     print(f"⏳ Progresso: {i}/{len(trades)} trades processados")

        # calcula lucro total
        if trade['porcentagemVariacao'] >= 0:
            lucro_total += trade['porcentagemVariacao']
        else:
            perda_total += trade['porcentagemVariacao']
        corte = 0.0
        # calcula numero de trades com acerto e erro
        if '_predicao' in trade and 'porcentagemVariacao' in trade:
            # print("predicao: ", trade['_predicao'])
            # if (trade['_predicao'] > corte and trade['porcentagemVariacao'] > 0) or (trade['_predicao'] < corte and trade['porcentagemVariacao'] < 0) or (trade['_predicao'] == corte and trade['porcentagemVariacao'] == 0):
            if (trade['_predicao'] >= corte and trade['porcentagemVariacao'] > 0):
                # print("predicao: ", trade['_predicao'])
                trades_acerto += 1
                trades_win += 1
                lucro += trade['porcentagemVariacao']
            elif (trade['_predicao'] >= corte and trade['porcentagemVariacao'] < 0):
                # trades_acerto += 1
                trades_erro += 1
                lucro -= trade['porcentagemVariacao']
                trades_loss += 1
            elif (trade['_predicao'] == corte and trade['porcentagemVariacao'] == 0):
                trades_acerto += 1
                trades_neutral += 1
            else:
                # if trade['porcentagemVariacao'] > 0:
                #     trades_win += 1
                # elif trade['porcentagemVariacao'] < 0:
                #     trades_loss += 1
                # else:
                #     trades_neutral += 1
                # trades_acerto += 1
                # trades_erro += 1
                n = 1

    print(f"🎯 Total de trades com acerto: {trades_acerto}")
    print(f"🎯 Total de trades com erro: {trades_erro}")
    if trades_acerto + trades_erro > 0:
        win_rate_predicao = round((trades_acerto / (trades_acerto + trades_erro)) * 100, 2)
    else:
        win_rate_predicao = 0
    rmse_xgb = round(calcular_rmse(trades), 2)

    metricas_adicionais = {
        'win_rate_predicao': win_rate_predicao,
        'rmse': rmse_xgb,
        'auc': calcular_auc(trades),
        'top-10': calcular_topk(trades, k=10),
        'top-5': calcular_topk(trades, k=5),
        'trades': count,
        'acertos': trades_acerto,
        'erros': trades_erro,
        'taxa_acerto': win_rate_predicao,
        'lucro_global': lucro_total,
        'perda_global': perda_total,
        'lucro_medio': lucro / trades_win,
    }
    print("-->", trades_win ,trades_win_total)
    winrate_win = round((trades_win / (trades_win_total)) * 100, 2)
    winrate_loss = round((trades_loss / (trades_loss_total)) * 100, 2)
    # winrate_neutral = round((trades_neutral / (trades_neutral_total)) * 100, 2)

    print(f"\n✅ Processamento concluído!")
    print(f"📊 Trades processados: {trades_processados}")
    print(f"🎯 Total de execuções: {trades_executados_total}")
    print(f"🎯 Win Rate: {win_rate_predicao}")
    print(f"🎯 RMSE: {rmse_xgb}")
    print(f"✅ Acertos: {trades_acerto}")
    print(f"❌ Erros: {trades_erro}")
    print(f"🎯 Chutes: {trades_acerto + trades_erro}")

    print(f"🟢 Win: ✅ {trades_win} : ❌ {trades_win_total - trades_win} / {trades_win_total} = {winrate_win}%")
    print(f"🔴 Loss: ✅ {trades_loss} : ❌ {trades_loss_total - trades_loss} / {trades_loss_total} = {winrate_loss}%")

    # print(f"🎯 Neutral: ✅ {trades_neutral} : ❌ {trades_neutral_total - trades_neutral} / {trades_neutral_total} = {winrate_neutral}%")
    print(f"🎯 Lucro Global: {lucro_total}")
    print(f"🎯 Perda Global: {perda_total}")
    print(f"🎯 Lucro: {lucro}")
    print(f"🎯 Lucro Médio: {lucro / trades_win}")

    print(f"⚠️  AUC: {calcular_auc(trades)}")
    print(f"🎯 Top-10: {calcular_topk(trades, k=10)}")
    print(f"🎯 Top-5: {calcular_topk(trades, k=5)}")
    
    # 3. Finaliza e calcula métricas
    print("\n📈 Calculando métricas finais...")
    resultados = manager.finalize_all(metricas_adicionais)
    
    # 4. Exibe resumo
    manager.print_summary(resultados)
    
    # 5. Salva resultados
    manager.save_results(resultados)
    
    print("\n🎉 Execução concluída com sucesso!")
    
    return resultados

def calcular_rmse(trades: list) -> float:

    # Calcula o RMSE (Root Mean Squared Error) entre as predições do XGB e o valor real (variacaoPercentual)
    import math

    predicoes = []
    reais = []
    rmse = 0
    for i, trade in enumerate(trades, 1):
        if '_predicao' in trade and 'porcentagemVariacao' in trade:
            predicoes.append(trade['_predicao'])
            reais.append(trade['porcentagemVariacao'])

    if predicoes and reais and len(predicoes) == len(reais):
        # Calcula o erro quadrático médio
        erros_quadraticos = [(float(p) - float(r)) ** 2 for p, r in zip(predicoes, reais)]
        mse = sum(erros_quadraticos) / len(erros_quadraticos)
        rmse = math.sqrt(mse)
        print(f"📏 RMSE entre as predições e os valores reais: {rmse:.6f}")
    else:
        print("⚠️ Não foi possível calcular o RMSE: faltam valores de predição ou variacaoPercentual.")
    return rmse
    
def calcular_auc(trades):
    """
    Calcula a AUC utilizando a lista ou dicionário de trades.
    Cada trade deve possuir os campos:
        - 'porcentagemVariacao': valor real da variação percentual (usado como alvo; positivo = 1, negativo ou zero = 0)
        - '_predicao': score/probabilidade predita
    Retorna o valor da AUC (float entre 0 e 1).
    """
    from sklearn.metrics import roc_auc_score
    import numpy as np
    
    # Extrai rótulos binários e predições
    y_true = []
    y_score = []
    for trade in trades:
        alvo = trade.get("porcentagemVariacao")
        # print("alvo: ", alvo, "predicao: ", trade.get("_predicao"))
        if alvo is None or trade.get("_predicao") is None:
            continue
        y_true.append(1 if alvo > 0 else 0)
        y_score.append(trade["_predicao"])

    # Verifica se há dados suficientes e classes balanceadas
    if len(y_true) == 0:
        return None
    
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    
    # Verifica se há pelo menos duas classes (0 e 1)
    if len(np.unique(y_true)) < 2:
        return None
    
    # Calcula AUC usando scikit-learn
    try:
        auc = float(roc_auc_score(y_true, y_score))
        return auc
    except ValueError:
        return None

def calcular_topk(trades, k=10):
    """
    Calcula a métrica Top-K utilizando a lista de trades.
    Cada trade deve possuir os campos:
        - 'porcentagemVariacao': valor real da variação percentual (usado como alvo; positivo = 1, negativo ou zero = 0)
        - '_predicao': score/probabilidade predita
    Args:
        trades: Lista de trades
        k: Número de melhores trades a considerar (padrão: 10)
    Retorna o valor da Top-K (float entre 0 e 1).
    """
    import numpy as np
    
    # Extrai rótulos binários e predições
    y_true = []
    y_score = []
    for trade in trades:
        alvo = trade.get("porcentagemVariacao")
        if alvo is None or trade.get("_predicao") is None:
            continue
        y_true.append(1 if alvo > 0 else 0)
        y_score.append(trade["_predicao"])

    # Verifica se há dados suficientes
    if len(y_true) == 0:
        return None
    
    y_true = np.array(y_true)
    y_score = np.array(y_score)
    
    # Verifica se há pelo menos duas classes (0 e 1)
    if len(np.unique(y_true)) < 2:
        return None
    
    # Verifica se k não é maior que o número total de trades
    k = min(k, len(y_true))
    
    # Ordena os trades por score (maior para menor)
    indices_ordenados = np.argsort(y_score)[::-1]
    
    # Pega os top-k trades
    top_k_indices = indices_ordenados[:k]
    top_k_labels = y_true[top_k_indices]
    
    # Calcula a precisão no top-k (quantos dos top-k são realmente positivos)
    top_k_precision = np.sum(top_k_labels) / k
    
    return float(top_k_precision)



def main():
    """
    Função principal para execução independente
    """
    # Carrega os trades
    print("\n📂 Carregando trades...")
    try:
        with open("../trades.json", "r") as f:
            trades_raw = json.load(f)
            trades = trades_raw.get("data", [])
        
        print(f"✅ {len(trades)} trades carregados")
        
    except Exception as e:
        print(f"❌ Erro ao carregar trades: {e}")
        return
    
    # Executa as estratégias
    resultados = run_strategies(trades)


if __name__ == "__main__":
    main()
