from pathlib import Path
import decimal
from datetime import datetime, timezone, timedelta, date
import json


DATA_DIR = Path("modelos/_data")

def _json_default(o):
    if isinstance(o, decimal.Decimal):
        return float(o)  # ou str(o) se preferir preservar formato
    if isinstance(o, (datetime, date)):
        return o.isoformat()
    return str(o)

def load_json(filename):
    with open(DATA_DIR / f"{filename}.json", "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(filename, data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_DIR / f"{filename}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)

def verifica_json(filename):
    return (DATA_DIR / f"{filename}.json").exists()

def get_data(time_inicio, time_fim, tipo="treino", refresh=False, incluir_dia_final=True, usar_utc=True):

    
    dt_in = datetime.strptime(time_inicio, "%Y-%m-%d")
    dt_out = datetime.strptime(time_fim, "%Y-%m-%d")
    if usar_utc:
        dt_in = dt_in.replace(tzinfo=timezone.utc)
        dt_out = dt_out.replace(tzinfo=timezone.utc)
    if incluir_dia_final:
        dt_out = dt_out + timedelta(days=1) - timedelta(milliseconds=1)

    filename = dt_in.strftime("%y%m%d") + "_" + dt_out.strftime("%y%m%d") + "_" + tipo
    if verifica_json(filename) and not refresh:
        data = load_json(filename)
    else:
        from load_data_mysql import load_data_mysql, load_data_mysql_teste
        if tipo == "treino":
            data = load_data_mysql(int(dt_in.timestamp() * 1000), int(dt_out.timestamp() * 1000))
        elif tipo == "teste":
            data = load_data_mysql_teste(int(dt_in.timestamp() * 1000), int(dt_out.timestamp() * 1000))
        else:
            raise ValueError(f"Tipo de dado inválido: {tipo}")
        # data = load_data_mysql(int(dt_in.timestamp() * 1000), int(dt_out.timestamp() * 1000))
        save_json(filename, data)

    print(f"🟢 Dados carregados com sucesso: {filename}")
    return data