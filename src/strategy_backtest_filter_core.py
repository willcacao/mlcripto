def filter_core(timestamp, num_csv):
    import csv
    import os
    NUM_CSV = num_csv if num_csv else 4
    # Usa o valor passado por parâmetro ou um valor padrão se não for fornecido
    TIMESTAMP = timestamp if timestamp else "21_08_25-14-25"
    WIN_RATE_MIN = 50
    EXPECTANCY_MIN = 4
    CSV_FILENAME = f"modelos/{TIMESTAMP}/_estrategias_resultados0.csv"

    linhas_core = []

    for i in range(1, NUM_CSV + 1):
        csv_core = f"modelos/{TIMESTAMP}/_estrategias_resultados{i}.csv"
        if not os.path.exists(csv_core):
            print(f"🟠 Arquivo não encontrado: {csv_core}")
            continue

        try:
            with open(csv_core, "r", encoding="utf-8") as csvfile:
                reader = csv.DictReader(csvfile)
                # reader = sorted(csv.DictReader(csvfile), key=lambda row: int(row.get("total_operacoes", 0)))
                
                for row in reader:
                    # print("🟠 Row: ", row)
                    rent = float(row.get("rentabilidade", 0) or 0)
                    win_rate = float(row.get("win_rate", 0) or 0)
                    expectancy = float(row.get("expectancy", 0) or 0)
                    if rent >= 0 and win_rate >= WIN_RATE_MIN and expectancy >= EXPECTANCY_MIN:
                        linhas_core.append(row)
        except Exception as e:
            print(f"❌ Erro ao carregar o CSV de estratégias: {e}")

        # print(csv_core)
    # print(len(linhas_core))

    try:
        # Ordena a lista de resumos por 'lucro_total' do maior para o menor antes de salvar
        resumos_lista_ordenada = sorted(linhas_core, key=lambda x: x.get('rentabilidade', 0), reverse=True)
        # print("🟠 Linhas lista ordenada: ", resumos_lista_ordenada)
        with open(CSV_FILENAME, "w", encoding="utf-8", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=linhas_core[0].keys())
            writer.writeheader()
            for linha in resumos_lista_ordenada:
                # print("🟠 Linha: ", linha)
                writer.writerow(linha)

        print(f"💾 Resumo das estratégias salvo em: {CSV_FILENAME}")
    except Exception as e:
        print(f"❌ Erro ao salvar CSV de resumos: {e}")

    # print(f"💾 Resultados salvos em: {CSV_FILENAME}")


if __name__ == "__main__":
    filter_core("wf_2508232303_240101_241102_6110d1/240101_240701", 4)

    # Carrega o arquivo CSV correspondente ao timestamp informado
    # csv_index = f"modelos/{timestamp}/_estrategias_resultados1.csv"
    # csv_core = f"modelos/{timestamp}/_estrategias_resultados{num_csv}.csv"