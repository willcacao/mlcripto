from utils.dbutils import execute_sql, test_connection

# Testar conexão
# if test_connection():
#     # Executar uma query
#     results = execute_sql("SELECT * FROM crypto_symbols LIMIT 10")
#     for row in results:
#         print(row['symbol'])

campo_variacao = 'variacaoComTaxa6c'
# campo_variacao = 'variacao6c'

def load_data_mysql(tr_s=None, tr_e=None):
    import json
    
    sql = (
        f"SELECT {campo_variacao} as porcentagemVariacao, entrada, symbol, timestamp, "
        "preco as precoCompra, "
        "preco6c as precoVenda "
        "FROM crypto_compiled "
        "WHERE timestamp >= %s AND timestamp <= %s "
        f"AND {campo_variacao} IS NOT NULL "
        # f"AND ({campo_variacao} > 0.015 or {campo_variacao} < -0.015)"
        # "AND (CAST(entrada->>'$.lat10' AS SIGNED) <= 1 or CAST(entrada->>'$.lat15' AS SIGNED) <= 1)"
        # "AND (CAST(entrada->>'$.adx1c' AS SIGNED) > 22)"
        # "AND ((candle_index = 6) or ({campo_variacao} > 0 and (symbol = 'BTCUSDT' or symbol = 'SOLUSDT' )))"
        # "AND ((candle_index = 6) or ({campo_variacao} > 0 and (symbol = 'BTCUSDT' or symbol = 'ETHUSDT' or symbol = 'SOLUSDT' or symbol = 'XRPUSDT'  or symbol = 'ADAUSDT' or symbol = 'XLMUSDT')))"
        "AND group_id = 1 "
        # "AND (group_id = 1 or group_id = 2)"
        # " or ((candle_index = 1 OR candle_index = 2 OR candle_index = 3 OR candle_index = 4 OR candle_index = 5) "
        # "and variacaoComTaxa6c > 0))"
        "AND (timestamp DIV 300) % 3 = 0 "
        "ORDER BY timestamp ASC"
    )
    sql2 = (
        "SELECT variacao6c as porcentagemVariacao, entrada, symbol, timestamp, "
        "preco as precoCompra, "
        "preco6c as precoVenda "
        "FROM crypto_compiled "
        "WHERE timestamp >= %s AND timestamp <= %s "
        "AND variacao6c IS NOT NULL "
        # "AND (variacao6c > 0.015 or variacao6c < -0.015)"
        # "AND (CAST(entrada->>'$.lat10' AS SIGNED) <= 1 or CAST(entrada->>'$.lat15' AS SIGNED) <= 1)"
        "AND (CAST(entrada->>'$.adx1c' AS SIGNED) > 25)"
        "AND (CAST(entrada->>'$.histograma1c' AS SIGNED) > 0)"
        "AND (CAST(entrada->>'$.mm50_1c' AS SIGNED) > 0)"
        # "AND ((candle_index = 6) or (variacaoComTaxa6c > 0 and (symbol = 'BTCUSDT' or symbol = 'SOLUSDT' )))"
        # "AND ((candle_index = 6) or (variacaoComTaxa6c > 0 and (symbol = 'BTCUSDT' or symbol = 'ETHUSDT' or symbol = 'SOLUSDT' or symbol = 'XRPUSDT'  or symbol = 'ADAUSDT' or symbol = 'XLMUSDT')))"
        # "AND group_id = 3 "
        "AND (group_id = 1)"
        # "AND (candle_index = 6 or candle_index = 3)"
        # " or ((candle_index = 1 OR candle_index = 2 OR candle_index = 3 OR candle_index = 4 OR candle_index = 5) "
        # "and variacaoComTaxa6c > 0))"
        "ORDER BY timestamp ASC"
    )
    params = (tr_s, tr_e)
    trades = execute_sql(sql, params)
    
    print("Parse dos campos JSON...")
    # Parse dos campos JSON
    for registro in trades:
        if 'entrada' in registro and isinstance(registro['entrada'], str):
            try:
                registro['entrada'] = json.loads(registro['entrada'])
                # print("entrada: ", len(registro['entrada']))

            except (json.JSONDecodeError, TypeError) as e:
                print(f"Erro ao fazer parse do campo 'entrada': {e}")
                registro['entrada'] = {}
        
        # Se houver outros campos JSON no futuro, adicione aqui
        # if 'saida' in registro and isinstance(registro['saida'], str):
        #     try:
        #         registro['saida'] = json.loads(registro['saida'])
        #     except (json.JSONDecodeError, TypeError):
        #         registro['saida'] = {}
    print("Parse dos campos JSON concluído")
    return trades

def load_data_mysql_teste(tr_s=None, tr_e=None):
    import json
    
    # sql = (
    #     "SELECT symbol, "
    #     "entrada, "
    #     "variacao6c as porcentagemVariacao, "
    #     "preco as precoCompra, "
    #     "preco6c as precoVenda, "
    #     "lucro6c as lucro, "
    #     "JSON_OBJECT('timestamp', timestamp + 1800) AS saida "
    #     "FROM crypto_compiled "
    #     "WHERE timestamp >= %s AND timestamp <= %s "
    #     "AND variacao6c IS NOT NULL "
    #     " and group_id = 1 "

    # )

    sql = (
        f"SELECT {campo_variacao} as porcentagemVariacao, entrada, symbol, timestamp,"
        "preco as precoCompra, "
        "preco6c as precoVenda "
        "FROM crypto_compiled "
        "WHERE timestamp >= %s AND timestamp <= %s "
        f"AND {campo_variacao} IS NOT NULL "
        # "AND (CAST(entrada->>'$.lat10' AS SIGNED) <= 1 or CAST(entrada->>'$.lat15' AS SIGNED) <= 1)"
        # "AND (CAST(entrada->>'$.adx1c' AS SIGNED) > 22)"
        # "AND ((candle_index = 6) or ({campo_variacao} > 0 and (symbol = 'BTCUSDT' or symbol = 'SOLUSDT' )))"
        # "AND ((candle_index = 6) or ({campo_variacao} > 0 and (symbol = 'BTCUSDT' or symbol = 'ETHUSDT' or symbol = 'SOLUSDT' or symbol = 'XRPUSDT'  or symbol = 'ADAUSDT' or symbol = 'XLMUSDT')))"
        "AND group_id = 7 "
        # "AND (group_id = 5 or group_id = 4)"
        # "AND (candle_index = 6 or candle_index = 3)"
        # " or ((candle_index = 1 OR candle_index = 2 OR candle_index = 3 OR candle_index = 4 OR candle_index = 5) "
        # f"and {campo_variacao} > 0))"
        # "AND (timestamp DIV 300) % 3 = 0 "
        "ORDER BY timestamp ASC"
    )

    params = (tr_s, tr_e)
    trades = execute_sql(sql, params)
    
    print("Parse dos campos JSON...")
    # Parse dos campos JSON
    for registro in trades:
        if 'entrada' in registro and isinstance(registro['entrada'], str):
            try:
                registro['entrada'] = json.loads(registro['entrada'])
                # print("entrada: ", len(registro['entrada']))
            except (json.JSONDecodeError, TypeError) as e:
                print(f"Erro ao fazer parse do campo 'entrada': {e}")
                registro['entrada'] = {}
        
        # Se houver outros campos JSON no futuro, adicione aqui
        # if 'saida' in registro and isinstance(registro['saida'], str):
        #     try:
        #         registro['saida'] = json.loads(registro['saida'])
        #     except (json.JSONDecodeError, TypeError):
        #         registro['saida'] = {}
    print("Parse dos campos JSON concluído")
    return trades

if __name__ == "__main__":
    teste = load_data_mysql(1735689600000, 1746057600000)
    print(teste)