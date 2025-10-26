import pandas as pd
import re
from pathlib import Path

# --- Configuração principal (ajuste aqui conforme seu CSV) -------------------
INPUT_CSV  = Path("modelos/wf_2508230120_240101_250630_6110d1/240201_240801/_resultados_completos.csv")   # caminho do seu CSV
OUTPUT_CSV = Path("modelos/wf_2508230120_240101_250630_6110d1/240201_240801/_ranking_indicadores.csv")     # saída desejada

# Nome da coluna que contém os "cores" de indicadores (ex.: "core", "cores", "combo"...)
CORE_COL = "core_final"  # <-- se seu CSV tem outro nome, troque aqui
CORE_INICIAL_COL = "core_inicial"  # <-- coluna que contém o indicador inicial

# Métricas existentes no seu CSV para ranquear os indicadores
# Coloque exatamente os nomes de colunas do seu arquivo.
# Exemplos comuns: "rmse", "topk", "score".
METRICS = ["rmse_final", "topk_final"]  # <-- ajuste para as métricas REALMENTE existentes no seu CSV

# Pesos por métrica (quanto cada métrica vale no cálculo dos pontos)
WEIGHTS = {
    "rmse_final": 1.0,   # como rmse é "menor é melhor", 1.0 já funciona bem
    "topk_final": 1.0    # se quiser priorizar topk, aumente o peso (ex.: 2.0)
}

# Direção por métrica: True = maior é melhor; False = menor é melhor
HIGHER_IS_BETTER = {
    "rmse_final": False,  # menor RMSE é melhor
    "topk_final": True    # maior topk é melhor
}

# Critério de ordenação final:
#   "sum"  = soma total de pontos (premia quem aparece muito em bons cores)
#   "mean" = média de pontos por aparição (premia qualidade média dos cores)
AGGREGATION = "sum"
# -----------------------------------------------------------------------------


# ----------------------- Funções utilitárias ---------------------------------
_SPLIT_RE = re.compile(r"[+,;|/\\\s]+")

def _explode_indicadores(core_val):
    """Quebra a string do core em uma lista de indicadores."""
    if pd.isna(core_val):
        return []
    
    core_str = str(core_val).strip()
    
    # Se for uma string que parece lista Python, extrair os elementos
    if core_str.startswith("['") and core_str.endswith("']"):
        # Remove [' e '] e divide por ', '
        core_str = core_str[2:-2]  # Remove [' e ']
        parts = [p.strip().strip("'\"") for p in core_str.split("', '")]
        return [p for p in parts if p and not re.fullmatch(r"\d+(\.\d+)?", p)]
    
    # Fallback para o método original
    parts = [p.strip() for p in _SPLIT_RE.split(core_str) if p and p.strip()]
    parts = [p for p in parts if not re.fullmatch(r"\d+(\.\d+)?", p)]
    return parts

def _minmax_points(series: pd.Series, higher_is_better: bool) -> pd.Series:
    """Normaliza uma série numérica para [0,1] respeitando a direção da métrica."""
    s = pd.to_numeric(series, errors="coerce")
    if not higher_is_better:
        s = -s  # inverter para que "maior seja melhor"
    s_min, s_max = s.min(), s.max()
    if pd.isna(s_min) or pd.isna(s_max) or s_min == s_max:
        return pd.Series(0.5, index=s.index)  # neutro quando constante/na
    return (s - s_min) / (s_max - s_min)

def _validar_config(df: pd.DataFrame, core_col: str, core_inicial_col: str, metrics: list, weights: dict, hib: dict):
    if core_col not in df.columns:
        raise ValueError(f"Coluna de cores '{core_col}' não encontrada no CSV. Colunas: {list(df.columns)}")
    if core_inicial_col not in df.columns:
        raise ValueError(f"Coluna de core inicial '{core_inicial_col}' não encontrada no CSV. Colunas: {list(df.columns)}")
    faltam = [m for m in metrics if m not in df.columns]
    if faltam:
        raise ValueError(f"Métricas não encontradas no CSV: {faltam}. Colunas: {list(df.columns)}")
    for m in metrics:
        if m not in weights:
            raise ValueError(f"Peso ausente para a métrica '{m}' em WEIGHTS.")
        if m not in hib:
            raise ValueError(f"Direção ausente para a métrica '{m}' em HIGHER_IS_BETTER.")

def montar_ranking(input_csv: Path,
                   output_csv: Path,
                   core_col: str,
                   core_inicial_col: str,
                   metrics: list[str],
                   weights: dict[str, float],
                   higher_is_better: dict[str, bool],
                   agg: str = "sum") -> pd.DataFrame:
    """
    Lê o CSV, computa pontos por linha e agrega por indicador.
    Retorna o DataFrame final e também salva em output_csv.
    """
    df = pd.read_csv(input_csv)
    _validar_config(df, core_col, core_inicial_col, metrics, weights, higher_is_better)

    # 1) Pontos por linha: soma( peso[m] * minmax(m) )
    pontos_cols = []
    for m in metrics:
        col_pts = f"__pts__{m}"
        df[col_pts] = _minmax_points(df[m], higher_is_better[m]) * float(weights[m])
        pontos_cols.append(col_pts)

    df["__row_points"] = df[pontos_cols].sum(axis=1)

    # 2) Para cada core_inicial, contar em quantos core_final ele aparece
    indicadores_contagem = {}
    indicadores_metricas = {}
    
    # Primeiro, criar lista de todos os core_final para busca
    todos_cores_finais = []
    for idx, row in df.iterrows():
        core_final = row[core_col]
        inds = _explode_indicadores(core_final)
        todos_cores_finais.append(inds)
    
    # Para cada core_inicial, verificar em quantos core_final ele aparece
    for idx, row in df.iterrows():
        core_inicial = row[core_inicial_col]
        if pd.isna(core_inicial) or not core_inicial:
            continue
            
        # Contar em quantos core_final este core_inicial aparece
        contagem = 0
        metricas_acumuladas = {m: 0.0 for m in metrics}
        
        for i, cores_finais in enumerate(todos_cores_finais):
            if core_inicial in cores_finais:
                contagem += 1
                # Acumular métricas da linha onde foi encontrado
                for m in metrics:
                    metricas_acumuladas[m] += df.at[i, m]
        
        if contagem > 0:
            indicadores_contagem[core_inicial] = contagem
            # Calcular médias das métricas
            indicadores_metricas[core_inicial] = {
                m: metricas_acumuladas[m] / contagem for m in metrics
            }
    
    # 3) Criar DataFrame do resultado
    linhas_resultado = []
    for indicador, contagem in indicadores_contagem.items():
        linha = {
            "indicador_analisado": indicador,
            "aparicoes": contagem,
            "pontos_total": contagem,  # Pontuação baseada na contagem
            "pontos_medio": contagem   # Média igual à contagem (1 por aparição)
        }
        # Adicionar médias das métricas
        for m in metrics:
            linha[f"media_{m}"] = indicadores_metricas[indicador][m]
        
        linhas_resultado.append(linha)
    
    grouped = pd.DataFrame(linhas_resultado)

    # renomear médias de métricas (já estão com o nome correto)
    # for m in metrics:
    #     grouped = grouped.rename(columns={f"metric::{m}": f"media_{m}"})

    # 4) Ordenação
    order_col = "pontos_total" if agg == "sum" else "pontos_medio"
    grouped = grouped.sort_values(order_col, ascending=False).reset_index(drop=True)

    # 5) Salvar
    grouped.to_csv(output_csv, index=False)
    return grouped


# ----------------------- Execução exemplo ------------------------------------
# Dica: rode uma vez assim para validar os nomes de colunas:
df = pd.read_csv(INPUT_CSV)
print("Colunas no CSV:", list(df.columns))

# Agora rode o ranking com os parâmetros definidos no topo:
ranking = montar_ranking(
    input_csv=INPUT_CSV,
    output_csv=OUTPUT_CSV,
    core_col=CORE_COL,
    core_inicial_col=CORE_INICIAL_COL,
    metrics=METRICS,
    weights=WEIGHTS,
    higher_is_better=HIGHER_IS_BETTER,
    agg=AGGREGATION
)

print(f"Ranking gerado com {len(ranking)} indicadores → {OUTPUT_CSV}")
print(ranking.head(10))