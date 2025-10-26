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
from load_data_mysql import load_data_mysql, load_data_mysql_teste
# from SanitizerService import SanitizerConfig, OutlierRule, DataSanitizer
# from SanitizerCurator import CuratorConfig, Stage1Config, Stage2Config, DatasetCurator
from SanitizerConfig import sanitizer, curator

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

    sulfixo: str = ""

def relatorio_historico(name_modelo: str, dados: list):
    """
    Salva um relatório histórico com as médias dos dados em um arquivo CSV.
    Recebe o nome do modelo e os dados (última linha com as médias) e adiciona
    uma linha no arquivo _relatorio_geral.csv.
    """
    import os
    import csv
    from datetime import datetime
    
    # Nome do arquivo de relatório histórico
    nome_arquivo = "_relatorio_geral.csv"
    caminho_arquivo = os.path.join("modelos", nome_arquivo)
    
    # Garantir que o diretório modelos existe
    os.makedirs("modelos", exist_ok=True)
    
    # Se o arquivo não existe, criar com cabeçalho
    arquivo_existe = os.path.exists(caminho_arquivo)
    
    try:
        with open(caminho_arquivo, "a", newline='', encoding="utf-8") as csvfile:
            # Se o arquivo não existe, escrever cabeçalho
            if not arquivo_existe:
                # Definir campos: data_hora + dados (sem periodo) + modelo por último
                campos_dados = [k for k in dados[0].keys() if k != 'periodo']
                campos = ['data_hora'] + campos_dados + ['modelo']
                writer = csv.DictWriter(csvfile, fieldnames=campos)
                writer.writeheader()
            
            # Adicionar linha com dados do modelo
            for linha in dados:
                # Remover 'periodo' se existir e criar linha com ordem correta
                linha_sem_periodo = {k: v for k, v in linha.items() if k != 'periodo'}
                linha_com_metadados = {
                    'data_hora': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                linha_com_metadados.update(linha_sem_periodo)
                linha_com_metadados['modelo'] = name_modelo  # Modelo por último
                
                # Escrever linha
                writer = csv.DictWriter(csvfile, fieldnames=linha_com_metadados.keys())
                writer.writerow(linha_com_metadados)
        
        print(f"✅ Relatório histórico atualizado: {caminho_arquivo}")
        
    except Exception as e:
        print(f"❌ Erro ao salvar relatório histórico: {e}")

    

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
    name_modelo = f"{ds}_{de}_{train_str}{test_str}{step_str}{expand_flag}{emb_str}{cfg.sulfixo}"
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

desempenho = []
def guardar_desempenho(resultado, resultadosFinais, periodo):

        
    linha = {
        'periodo': periodo,
        'auc_rmse1': round(resultado['rmse_final'], 5),
        'top_k': round(resultado['topk_final'], 5),
        'auc_rmse2': round(resultadosFinais['auc'], 5),
        'top-10': round(resultadosFinais['top-10'], 2),
        'top-5': round(resultadosFinais['top-5'], 2),
        'winrate': round(resultadosFinais['win_rate_predicao'], 2),
        'lucro_medio': round(resultadosFinais['lucro_medio'], 2),
    }

    desempenho.append(linha)

def salvar_desempenho(name_dir: str, nome_arquivo: str = "resultado_geral.csv"):

    import os
    import csv
    dados = desempenho

    media_auc_rmse1 = sum(item['auc_rmse1'] for item in dados) / len(dados)
    media_top_k = sum(item['top_k'] for item in dados) / len(dados)
    # media_score = sum(item['score'] for item in dados) / len(dados)
    media_auc_rmse2 = sum(item['auc_rmse2'] for item in dados) / len(dados)
    media_top_10 = sum(item['top-10'] for item in dados) / len(dados)
    media_top_5 = sum(item['top-5'] for item in dados) / len(dados)
    media_winrate = sum(item['winrate'] for item in dados) / len(dados)
    media_lucro_medio = sum(item['lucro_medio'] for item in dados) / len(dados)
    dados.append({
        'periodo': 'MEDIA_FINAL',
        'auc_rmse1': round(media_auc_rmse1, 5),
        'top_k': round(media_top_k, 5),
        'auc_rmse2': round(media_auc_rmse2, 5),
        'top-10': round(media_top_10, 2),
        'top-5': round(media_top_5, 2),
        'winrate': round(media_winrate, 2),
        'lucro_medio': round(media_lucro_medio, 2),
    })

    # print('dados --> ', dados)

    # Garantir que o diretório existe
    os.makedirs(f'modelos/{name_dir}', exist_ok=True)
    caminho_csv = os.path.join(f'modelos/{name_dir}', nome_arquivo)

    # Extrair campos/colunas preservando ordem desejada
    campos_fixos = ['periodo', 'auc_rmse1', 'top_k', 'auc_rmse2', 'top-10', 'top-5', 'winrate', 'lucro_medio']
    # Garantir que todas as chaves presentes em dados apareçam (extras ao final)
    chaves_encontradas = []
    for item in dados:
        for k in item.keys():
            if k not in chaves_encontradas and k not in campos_fixos:
                chaves_encontradas.append(k)
    campos = campos_fixos + chaves_encontradas

    try:
        with open(caminho_csv, "w", newline='', encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=campos)
            writer.writeheader()
            writer.writerows(dados)
        print(f"✅ Resultado salvo como CSV em: {caminho_csv}")
        
        # Chamar relatorio_historico com a última linha (média)
        linha_media = dados[-1]  # Última linha contém as médias
        relatorio_historico(name_dir, [linha_media])
        
    except Exception as e:
        print(f"❌ Erro ao salvar resultado como CSV: {e}")


def run_walk_forward(cfg: WFConfig,name_modelo:str):
    """
    Loop principal mínimo: apenas itera janelas e indica onde suas funções entram.
    """
    import json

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
        # load data mysql
        dados_json_treino = load_data_mysql(int(tr_s.timestamp() * 1000), int(tr_e.timestamp() * 1000));
        dados_json_teste = load_data_mysql_teste(int(te_s.timestamp() * 1000), int(te_e.timestamp() * 1000));

        dados = dados_json_treino

        name_dir = tr_s.strftime("%y%m%d") + "_" + tr_e.strftime("%y%m%d")
        name_teste = te_s.strftime("%y%m%d") + "_" + te_e.strftime("%y%m%d")
        # print(f"Diretorio: {name_dir}")
        timestamp = name_modelo + "/" + name_dir
        num_trades_positivos_dados = sum(1 for d in dados if d.get("porcentagemVariacao", 0) > 0)
        num_trades_negativos_dados = sum(1 for d in dados if d.get("porcentagemVariacao", 0) < 0)
        num_trades_neutros_dados = sum(1 for d in dados if d.get("porcentagemVariacao", 0) == 0)

        print(f"⚠️ Total antes do tratamento: {len(dados)}")
        print(f"🟢 Positivos: {num_trades_positivos_dados}")
        print(f"🔴 Negativos: {num_trades_negativos_dados}")
        print(f"🟡 Neutros: {num_trades_neutros_dados}")


    #     pos = 115
    #     neg = 30
    #     zero = 6

    #     # 🔶 1) Curator
    #     dados = curator(dados=dados,sub=5,pos=pos,neg=neg,zero=zero)
    #     dados = curator(dados=dados,sub=4,pos=pos,neg=neg,zero=zero)
    #     dados = curator(dados=dados,sub=3,pos=pos,neg=neg,zero=zero)
    #     dados = curator(dados=dados,sub=2,pos=pos,neg=neg,zero=zero)
    #     dados = curator(dados=dados,sub=1,pos=pos,neg=neg,zero=zero)

    #     # 🔶 2) Sanitizer
    #     dados = sanitizer(dados)

    #     # print(json.dumps(relatorio_san, indent=2, ensure_ascii=False))

    #    # Conta o número de trades positivos em dados_curados
    #     num_trades_positivos_dados = sum(1 for d in dados if d.get("porcentagemVariacao", 0) > 0)
    #     num_trades_negativos_dados = sum(1 for d in dados if d.get("porcentagemVariacao", 0) < 0)
    #     num_trades_neutros_dados = sum(1 for d in dados if d.get("porcentagemVariacao", 0) == 0)
    #     print(f"⚠️ Total pós tratamento: {len(dados)}")
    #     print(f"🟢 Positivos: {num_trades_positivos_dados}")
    #     print(f"🔴 Negativos: {num_trades_negativos_dados}")
    #     print(f"🟡 Neutros: {num_trades_neutros_dados}")

        if 1 == 1:

            # 🟠 Executar core finder
            config = {
                # 'target_indicadores': ["rsi", "adx", "roc"]
                'MODO': "cls",
                'TEST_ALL_TOGETHER': 'True'
            }
            resultados_core = run_core_finder(config,dados,name_modelo,name_dir)
            desempenho_result = resultados_core['modelos_salvos'][0];
            # desempenho_result = {"periodo": name_dir, **desempenho_result}

        # 🟠 Calcular resultado final
        STRATEGY_CONFIG['estrategia1']['config']['saldoInicial'] = ULTIMO_SALDO
        STRATEGY_CONFIG['estrategia1']['parametros']['data']['inicio'] = int(tr_s.timestamp() * 1000)
        STRATEGY_CONFIG['estrategia1']['parametros']['data']['fim'] = int(tr_e.timestamp() * 1000)
        RUNNER_CONFIG['PROPORCAO_TESTE'] = 0.001

        if 1 == 1:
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

            guardar_desempenho(desempenho_result,resultados['resultados_completos']['estrategia1']['metricas'], name_dir)        
            # print(f"🟠 Resultados Finais: {resultados['resultados_completos']['estrategia1']['metricas']}")
        pass

    salvar_desempenho(name_dir=name_modelo)
    # Soar um beep no console quando terminar
    print('\a')
    import subprocess

    # arquivo = f"modelos/{name_modelo}/resultados_estrategias.csv"
    # subprocess.run(["open", arquivo])
    

# ===== Exemplo de uso =====trades
if __name__ == "__main__":
    # Exemplo MENSAL (6m treino, 1m teste, passo mensal)
    import time
    time = time.time()
    cfg = WFConfig(
        data_start = pd.Timestamp("2024-01-01"), #wf250202_250630_6_1_1_0_d1
        # data_end   = pd.Timestamp("2024-11-02"),
        data_end   = pd.Timestamp("2025-06-30"),
        train_window = pd.DateOffset(months=6),
        test_window  = pd.DateOffset(months=1),
        step         = pd.DateOffset(days=15),
        expanding    = False,                    # True = acumulando; False = rolling fixo
        embargo      = pd.DateOffset(days=1),
        name_json    = "trades/Est5.json",
        sulfixo      = "_a_"+str(time)
    )
    name_modelo = make_run_id(cfg)
    print(f"Modelo: {name_modelo}")
    run_walk_forward(cfg,name_modelo)
