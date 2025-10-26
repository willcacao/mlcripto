# walk_forward_core.py
# Gerenciador mínimo de janelas deslizantes (rolling/expanding) com embargo e passo configuráveis.
# Foco: fornecer (train_start, train_end, test_start, test_end) para você PLUGAR suas funções.
#
# Onde plugar:
#   - inner_select_fn(tr_s, tr_e)   # opcional (seleção/validação interna)
#   - train_fn(tr_s, tr_e, ...)     # treino do modelo
#   - test_fn(te_s, te_e, ...)      # avaliação no período de teste
#
# Para usar por SEMANAS, troque os DateOffset:
#   train_window=pd.DateOffset(weeks=12)
#   test_window =pd.DateOffset(weeks=1)
#   step        =pd.DateOffset(weeks=1)
#
# Para DIAS/HORAS, idem (days=..., hours=...).

from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
import json
from coreFinderService import run_core_finder
from datetime import datetime
from strategy_backtest_runner import strategy_runner
import os
from strategy_backtest_filter_core import filter_core
from load_data import load_data, name_json

timestamp = datetime.now().strftime("%d%m%y_%H%M%S")

@dataclass
class WFConfig:
    # Horizonte total
    data_start: pd.Timestamp
    data_end:   pd.Timestamp

    # Tamanhos das janelas
    train_window: pd.DateOffset          # ex.: pd.DateOffset(months=6)  | weeks=12 | days=90 | hours=720
    test_window:  pd.DateOffset          # ex.: pd.DateOffset(months=1)  | weeks=1  | days=7  | hours=168

    # Passo do deslizamento (quanto anda por iteração)
    step: pd.DateOffset                  # ex.: pd.DateOffset(months=1)  | weeks=1  | days=7  | hours=24

    # Modo de treino
    expanding: bool = False              # True = acumula desde data_start; False = rolling fixo (usa train_window)

    # Gap entre treino → teste (evita contágio temporal)
    embargo: pd.DateOffset = pd.DateOffset(days=0)

    name_json: str = "trades30m.json"

def iter_windows(cfg: WFConfig):
    """
    Gera tuplas (train_start, train_end, test_start, test_end) ao longo do período.
    Regras:
      - anchor = fim do treino (train_end) e avança somente por 'step' (avanço único)
      - expanding=True  -> train_start = data_start
        expanding=False -> train_start = max(data_start, train_end - train_window)
      - test_start = train_end + embargo
      - test_end   = min(data_end, test_start + test_window)
      - para quando test_start ultrapassa data_end
    """
    # Primeira âncora:
    # - rolling: começa quando já existe janela completa de treino
    # - expanding: começa com um mínimo de passo (primeiro treino curto e cresce)
    anchor = (cfg.data_start + cfg.train_window) if not cfg.expanding else (cfg.data_start + cfg.step)

    while True:
        train_end = anchor
        if train_end > cfg.data_end:
            break

        if cfg.expanding:
            train_start = cfg.data_start
        else:
            train_start = max(cfg.data_start, train_end - cfg.train_window)

        test_start = train_end + cfg.embargo
        if test_start > cfg.data_end:
            break

        test_end = min(cfg.data_end, test_start + cfg.test_window)

        # Sanidade: só emite janelas válidas
        if train_start < train_end and test_start < test_end:
            yield (train_start, train_end, test_start, test_end)

        # Avanço ÚNICO e previsível
        anchor = anchor + cfg.step

def make_run_id(cfg: "WFConfig", prefix="wf") -> str:
    """
    Gera um nome curto baseado nos parâmetros principais da config.
    Exemplo: wf250220_250630_6_1_1_0_d1
    """
    # datas curtas YYMMDD
    ds = cfg.data_start.strftime("%y%m%d")
    de = cfg.data_end.strftime("%y%m%d")

    # meses ou dias (só o maior valor)
    def off_to_str(off: pd.DateOffset) -> str:
        if "months" in off.kwds and off.kwds["months"]:
            return str(off.kwds["months"])
        if "days" in off.kwds and off.kwds["days"]:
            return f"d{off.kwds['days']}"
        return "0"

    train_str = off_to_str(cfg.train_window)
    test_str  = off_to_str(cfg.test_window)
    step_str  = off_to_str(cfg.step)
    emb_str   = off_to_str(cfg.embargo)

    expand_flag = "1" if cfg.expanding else "0"

    timestamp = datetime.now().strftime("%y%m%d%H%M")
    name_modelo = f"{ds}_{de}_{train_str}{test_str}{step_str}{expand_flag}{emb_str}"
    import os

    import glob
    caminhos = glob.glob(os.path.join("modelos", f"*{str(name_modelo)}"))
    if len(caminhos) > 0:
        print(f"⚠️ Já existe diretório(s) com final '{name_modelo}':")
        for c in caminhos:
            nome = c.split("/")[-1]
            print(f"   - {nome}")
            return nome
    else:
        return f"{prefix}_{timestamp}_{name_modelo}"

def calcular_totais_estrategias(linhas_csv):
    """
    Calcula os totais de todas as estratégias acumuladas
    """
    if not linhas_csv:
        return None
    
    totais = {
        'saldo_final_total': 0,
        'rentabilidade_total': 0,
        'win_rate_total': 0,
        'total_operacoes': 0,
        'lucro_total': 0,
        'perda_total': 0,
        'expectancy_total': 0,
        'profit_factor_total': 0,
        'operacoes_com_lucro': 0,
        'operacoes_com_prejuizo': 0,
        'rmse': 0,
        'trades': 0,
        'acertos': 0,
        'erros': 0,
        'taxa_acerto': 0,
        'lucro_global': 0,
        'perda_global': 0,
        'num_estrategias': len(linhas_csv)
    }
    
    for linha in linhas_csv:
        # totais['saldo_final_total'] += float(linha.get('saldo_final', 0))
        totais['saldo_final_total'] = float(linha.get('saldo_final', 0))
        totais['rentabilidade_total'] += float(linha.get('rentabilidade', 0))
        totais['win_rate_total'] += float(linha.get('win_rate', 0))
        totais['total_operacoes'] += int(linha.get('total_operacoes', 0))
        totais['lucro_total'] += round(float(linha.get('lucro_total', 0)), 2)
        totais['perda_total'] += round(float(linha.get('perda_total', 0)), 2)
        totais['expectancy_total'] += round(float(linha.get('expectancy', 0)), 2)
        totais['profit_factor_total'] += round(float(linha.get('profit_factor', 0)), 2)
        totais['operacoes_com_lucro'] += int(linha.get('operacoes_com_lucro', 0))
        totais['operacoes_com_prejuizo'] += int(linha.get('operacoes_com_prejuizo', 0))
        totais['rmse'] += float(linha.get('rmse', 0))
        totais['trades'] += int(linha.get('trades', 0))
        totais['acertos'] += int(linha.get('acertos', 0))
        totais['erros'] += int(linha.get('erros', 0))
        totais['taxa_acerto'] += float(linha.get('taxa_acerto', 0))
        totais['lucro_global'] += round(float(linha.get('lucro_global', 0)), 2)
        totais['perda_global'] += round(float(linha.get('perda_global', 0)), 2)
    
    # Calcular médias
    if totais['num_estrategias'] > 0:
        # totais['rentabilidade_media'] = round(totais['rentabilidade_total'] / totais['num_estrategias'], 2)
        totais['rentabilidade_media'] = round(totais['rentabilidade_total'], 2)
        totais['win_rate_medio'] = round(totais['win_rate_total'] / totais['num_estrategias'], 2)
        totais['expectancy_medio'] = round(totais['expectancy_total'] / totais['num_estrategias'], 2)
        totais['profit_factor_medio'] = round(totais['profit_factor_total'] / totais['num_estrategias'], 2)
        totais['rmse'] = round(totais['rmse'] / totais['num_estrategias'], 2)
        totais['taxa_acerto'] = round(totais['taxa_acerto'] / totais['num_estrategias'], 2)

    # Win Rate baseado no total real
    win_rate_real = round((totais['operacoes_com_lucro'] / totais['total_operacoes']) * 100 if totais['total_operacoes'] > 0 else 0, 2)
    totais['win_rate_medio'] = win_rate_real
    # Profit Factor baseado no total real
    profit_factor_real = round(totais['lucro_total'] / totais['perda_total'] if totais['perda_total'] > 0 else 0, 2)
    totais['profit_factor_medio'] = profit_factor_real

    totais['rentabilidade_media'] = round(((totais['saldo_final_total'] / 1000) - 1) * 100, 2)
    totais['saldo_final_total'] = round(totais['saldo_final_total'] - 1000, 2)
    totais['lucro_total'] = round(totais['lucro_total'], 2)
    totais['perda_total'] = round(totais['perda_total'], 2)
    # totais['lucro_total'] = float(f"{totais['lucro_total']:.2f}")
    # totais['perda_total'] = float(f"{totais['perda_total']:.2f}")


    return totais

def salvar_resultados(resultados, name_modelo, periodo):
    """
    Salva os resultados em CSV com período
    Se o arquivo já existe, adiciona os novos dados
    Se não existe, cria um novo arquivo
    Inclui uma linha de totais gerais no final
    """
    import os
    import csv
    import json
    from datetime import datetime
    
    # Verificar se name_modelo foi fornecido
    if name_modelo is None:
        print("❌ Erro: name_modelo é obrigatório")
        return
    
    # Criar diretório se não existir
    diretorio_modelo = os.path.join("modelos", str(name_modelo))
    os.makedirs(diretorio_modelo, exist_ok=True)
    
    # Caminho do arquivo CSV
    caminho_csv = os.path.join(diretorio_modelo, "resultados_estrategias_"+timestamp+".csv")
    
    # Campos do CSV
    campos = [
        'periodo', 'id_estrategia', 'saldo_final', 'rentabilidade', 'win_rate', 'expectancy',
        'profit_factor', 'lucro_total', 'perda_total' ,'total_operacoes' , 'operacoes_com_lucro',
        'operacoes_com_prejuizo','rmse','trades','acertos','erros','taxa_acerto','lucro_global',
        # 'perda_global',
    ]
    
    # Carregar dados existentes se o arquivo existir
    linhas_existentes = []
    if os.path.exists(caminho_csv):
        print(f"📁 Arquivo CSV existente encontrado: {caminho_csv}")
        try:
            with open(caminho_csv, "r", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                linhas_existentes = list(reader)
                # Remover linha de totais se existir
                linhas_existentes = [linha for linha in linhas_existentes if linha.get('periodo') != 'TOTAL']
                print(f"📊 Carregadas {len(linhas_existentes)} linhas existentes")
        except Exception as e:
            print(f"❌ Erro ao carregar CSV existente: {e}")
            linhas_existentes = []
    else:
        print(f"🆕 Criando novo arquivo CSV: {caminho_csv}")
    
    # Preparar novos dados
    novas_linhas = []
    for estrategia_id, dados in resultados.items():
        if isinstance(dados, dict) and 'id' in dados:
            nova_linha = {
                'periodo': periodo,
                'id_estrategia': dados['id'],
                'saldo_final': dados.get('saldo_final', 0),
                'rentabilidade': dados.get('rentabilidade', 0),
                'win_rate': dados.get('win_rate', 0),
                'total_operacoes': dados.get('total_operacoes', 0),
                'lucro_total': dados.get('lucro_total', 0),
                'perda_total': dados.get('perda_total', 0),
                'expectancy': dados.get('expectancy', 0),
                'profit_factor': dados.get('profit_factor', 0),
                'operacoes_com_lucro': dados.get('operacoes_com_lucro', 0),
                'operacoes_com_prejuizo': dados.get('operacoes_com_prejuizo', 0),
                'rmse': dados.get('rmse', 0),
                'trades': dados.get('trades', 0),
                'acertos': dados.get('acertos', 0),
                'erros': dados.get('erros', 0),
                'taxa_acerto': dados.get('taxa_acerto', 0),
                'lucro_global': dados.get('lucro_global', 0),
                # 'perda_global': dados.get('perda_global', 0)
            }
            novas_linhas.append(nova_linha)
    
    # Combinar dados existentes com novos
    todas_linhas = linhas_existentes + novas_linhas
    
    # Calcular totais gerais
    totais = calcular_totais_estrategias(todas_linhas)
    
    # Criar linha de totais para o CSV
    if totais:
        linha_totais = {
            'periodo': 'TOTAL',
            'id_estrategia': 'TOTAL_GERAL',
            'saldo_final': totais['saldo_final_total'],
            'rentabilidade': totais['rentabilidade_media'],
            'win_rate': totais['win_rate_medio'],
            'total_operacoes': totais['total_operacoes'],
            'lucro_total': totais['lucro_total'],
            'perda_total': totais['perda_total'],
            'expectancy': totais['expectancy_medio'],
            'profit_factor': totais['profit_factor_medio'],
            'operacoes_com_lucro': totais['operacoes_com_lucro'],
            'operacoes_com_prejuizo': totais['operacoes_com_prejuizo'],
            'rmse': totais['rmse'],
            'trades': totais['trades'],
            'acertos': totais['acertos'],
            'erros': totais['erros'],
            'taxa_acerto': totais['taxa_acerto'],
            'lucro_total': totais['lucro_total'],
            'perda_total': totais['perda_total']
        }
        todas_linhas.append(linha_totais)
    
    # Salvar CSV
    try:
        with open(caminho_csv, "w", newline='', encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=campos)
            writer.writeheader()
            writer.writerows(todas_linhas)
        
        print(f"✅ Dados salvos com sucesso em: {caminho_csv}")
        print(f"📈 Total de estratégias no arquivo: {len(todas_linhas) - 1}")  # -1 para não contar a linha TOTAL
        print(f"📊 Linha de totais incluída no CSV")
        
        # Salvar totais também em JSON separado
        if totais:
            caminho_totais = os.path.join(diretorio_modelo, "totais_estrategias.json")
            with open(caminho_totais, "w", encoding="utf-8") as f:
                json.dump(totais, f, indent=2, ensure_ascii=False)
            print(f"📊 Totais também salvos em JSON: {caminho_totais}")
            print(f"💰 Saldo final total: R$ {totais['saldo_final_total']:.2f}")
            print(f"📊 Win rate médio: {totais['win_rate_medio']:.2f}%")
            print(f"📈 Rentabilidade média: {totais['rentabilidade_media']:.2f}%")
        
    except Exception as e:
        print(f"❌ Erro ao salvar CSV: {e}")

def run_walk_forward(cfg: WFConfig,name_modelo:str):
    """
    Loop principal mínimo: apenas itera janelas e indica onde suas funções entram.
    """

    # Deletar o arquivo resultados_estrategias.csv se existir na pasta "modelos"
    import os

    caminho_csv_resultados = os.path.join("modelos/"+name_modelo, "resultados_estrategias.csv")
    if os.path.exists(caminho_csv_resultados):
        try:
            os.remove(caminho_csv_resultados)
            print(f"🗑️ Arquivo {caminho_csv_resultados} deletado com sucesso.")
        except Exception as e:
            print(f"❌ Erro ao deletar o arquivo {caminho_csv_resultados}: {e}")

    
    STRATEGY_CONFIG = {
        "estrategia1": {
            "on": True,
            "config": {
                "numeroMaximoPares": 3,
                "saldoInicial": 1000,
                "taxaPadrao": 0.001,
            },
            "parametros": {
                "corte": { "min": 0 },
                "json": "trades0_b.json",
                "data": {
                    "inicio": 0,
                    "fim": 0
                }

            }
        }
    }
    ULTIMO_SALDO = 1000
    RUNNER_CONFIG = {
        "STRATEGY_CONFIG": STRATEGY_CONFIG,
        "PROPORCAO_TESTE": 0.7
    }

    for i, (tr_s, tr_e, te_s, te_e) in enumerate(iter_windows(cfg), start=1):

        print("\n" + "🔹"*30)
        print(f"🟩  === Passo {i} === 🟩")
        print("🔹"*30 + "")
        print(f"\n🕐 {datetime.now().strftime('%d/%m/%Y %H:%M')}")
        print(f"Treino: {tr_s} → {tr_e}")
        print(f"Teste : {te_s} → {te_e}")

        

        # 🟠 Carregar dados
        dados_json_treino, dados_json_teste = load_data(
            int(tr_s.timestamp() * 1000), int(tr_e.timestamp() * 1000), 
            int(te_s.timestamp() * 1000), int(te_e.timestamp() * 1000),
            cfg.name_json
        )
        print(f"▫️ Dados de treino: {len(dados_json_treino)}")
        print(f"▫️ Dados de teste: {len(dados_json_teste)}")
        # print(f"▫️ Dados de treino: {dados_json_treino[0]}")
        # print(f"▫️ Dados de teste: {dados_json_teste[0]}")
        name_dir = tr_s.strftime("%y%m%d") + "_" + tr_e.strftime("%y%m%d")
        name_teste = te_s.strftime("%y%m%d") + "_" + te_e.strftime("%y%m%d")
        # print(f"Diretorio: {name_dir}")
        timestamp = name_modelo + "/" + name_dir

        if 1 == 1:

            # 🟠 Executar core finder
            config = {
                # 'target_indicadores': ["rsi", "adx", "roc"]
                'MODO': "cls"
            }
            run_core_finder(config,dados_json_treino,name_modelo,name_dir)

        if 1 == 2:
            # 🟠 Executar estratégias
            import os
            count_strategies = 1
            dados_json_treino2, dados_json_teste2 = load_data(
                int(tr_s.timestamp() * 1000), int(tr_e.timestamp() * 1000), 
                int(te_s.timestamp() * 1000), int(te_e.timestamp() * 1000),
                "trades0_b.json")
            dados_json_treino2 = [trade for trade in dados_json_treino2 if trade['symbol'] != 'BTCUSDT']
            dados_json_teste2 = [trade for trade in dados_json_teste2 if trade['symbol'] != 'BTCUSDT']
            # print(f"▫️ Dados de treino: {dados_json_treino2[0]}")
            # print(f"▫️ Dados de teste: {dados_json_teste2[0]}")

        if 1 == 2:
            RUNNER_CONFIG['PROPORCAO_TESTE'] = 0.001
            for i in range(1, count_strategies + 1):
                strategy_runner(timestamp,i,dados_json_treino2,RUNNER_CONFIG)
                print(f"Executando estratégia {i} do modelo {timestamp}")

            # 🟠 Filtrar core para analise final
            filter_core(timestamp,count_strategies)
            # print(f"🔴 ULTIMO_SALDO: {ULTIMO_SALDO}")

        # # se quiser combinado os dados de teste
        # dados_combinados = [*dados_json_teste, *dados_json_teste2]
        # # Ordenar por timestamp, mantendo a ordem original quando iguais
        # dados_combinados.sort(key=lambda x: x['entrada']['timestamp'])

        # 🟠 Calcular resultado final
        STRATEGY_CONFIG['estrategia1']['config']['saldoInicial'] = ULTIMO_SALDO
        STRATEGY_CONFIG['estrategia1']['parametros']['data']['inicio'] = int(tr_s.timestamp() * 1000)
        STRATEGY_CONFIG['estrategia1']['parametros']['data']['fim'] = int(tr_e.timestamp() * 1000)
        RUNNER_CONFIG['PROPORCAO_TESTE'] = 0.001

        if i == 2:
            #     dados_json_teste = dados_json_treino + dados_json_teste

            resultados = strategy_runner(timestamp,0,dados_json_teste,RUNNER_CONFIG)
            # resultados = strategy_runner(timestamp,0,dados_combinados,RUNNER_CONFIG)
            # print(f"🟠 Resultados Finais: {resultados}")

            salvar_resultados(resultados['resumos'], name_modelo, name_teste)
            # print(f"Dados de treino: {dados_json_treino[0]}")
            # print(f"Dados de teste: {dados_json_teste[0]}")

            ULTIMO_SALDO = resultados['resumos']['estrategia1']['saldo_final']
            # (se quiser) logging externo aqui
            # save_fn(i, tr_s, tr_e, te_s, te_e, test_metrics)
        pass
    
# name_json = "trades0.json"
# dados_json = None
# def load_data(tr_s, tr_e, te_s, te_e, name_json="trades0.json"):
#     global dados_json
#     if dados_json is None:
#         with open(name_json, "r") as f:
#             dados_json = json.load(f)
#     trades = dados_json["data"]
#     dados_json_treino = [d for d in trades if d["entrada"]["timestamp"] >= tr_s and d["entrada"]["timestamp"] <= tr_e]
#     dados_json_teste = [d for d in trades if d["entrada"]["timestamp"] >= te_s and d["entrada"]["timestamp"] <= te_e]
#     return dados_json_treino, dados_json_teste

# ===== Exemplo de uso =====trades
if __name__ == "__main__":
    # Exemplo MENSAL (6m treino, 1m teste, passo mensal)
    cfg = WFConfig(
        data_start = pd.Timestamp("2024-01-01"), #wf250202_250630_6_1_1_0_d1
        # data_end   = pd.Timestamp("2024-11-02"),
        data_end   = pd.Timestamp("2025-06-28"),
        train_window = pd.DateOffset(months=6),
        test_window  = pd.DateOffset(months=1),
        step         = pd.DateOffset(months=1),
        expanding    = False,                    # True = acumulando; False = rolling fixo
        embargo      = pd.DateOffset(days=1),
        name_json    = "trades/Est5.json"
    )
    name_modelo = make_run_id(cfg)
    print(f"Modelo: {name_modelo}")
    run_walk_forward(cfg,name_modelo)

    # # Exemplo SEMANAL (descomente se quiser testar semanas)
    # cfg_weekly = WFConfig(
    #     data_start = pd.Timestamp("2023-01-01"),
    #     data_end   = pd.Timestamp("2024-12-31"),
    #     train_window = pd.DateOffset(weeks=12),
    #     test_window  = pd.DateOffset(weeks=1),
    #     step         = pd.DateOffset(weeks=1),
    #     expanding    = False,
    #     embargo      = pd.DateOffset(days=1),
    # )
    # run_walk_forward(cfg_weekly)