import json

name_json = "trades0.json"
dados_json = {}  # Mudando de lista para dicionário

def load_data(tr_s=None, tr_e=None, te_s=None, te_e=None, name_json="trades0.json", filtros=None):
    # print("Carregando dados: ", name_json)
    global dados_json
    
    # Verifica se o arquivo já foi carregado no cache
    if name_json not in dados_json:
        with open(name_json, "r") as f:
            dados_json[name_json] = json.load(f)
    
    trades = dados_json[name_json]["data"]
    
    # Aplica filtros por indicadores na chave "entrada" (se fornecidos)
    if filtros:
        def atende_filtros(trade):
            entrada = trade.get("entrada", {})
            for chave, valor_filtro in filtros.items():
                valor_entrada = entrada.get(chave)
                if valor_entrada is None:
                    return False
                # Se ambos forem numéricos, usa comparador ">="; caso contrário, igualdade
                if isinstance(valor_filtro, (int, float)) and isinstance(valor_entrada, (int, float)):
                    if not (valor_entrada >= valor_filtro):
                        return False
                else:
                    if not (valor_entrada == valor_filtro):
                        return False
            return True
        trades = [t for t in trades if atende_filtros(t)]
    # print("Trades len: ", len(trades))
    
    dados_json_treino = None
    dados_json_teste = None
    
    if tr_s is not None:
        dados_json_treino = [d for d in trades if d["entrada"]["timestamp"] >= tr_s and d["entrada"]["timestamp"] <= tr_e]
    if te_s is not None:
        dados_json_teste = [d for d in trades if d["entrada"]["timestamp"] >= te_s and d["entrada"]["timestamp"] <= te_e]
    
    # print("Dados json treino: ", len(dados_json_treino))
    # print("Dados json teste: ", len(dados_json_teste))  
    return dados_json_treino, dados_json_teste
        
    # 1719878400 2024-07-02
    # 1722556800 2024-08-02