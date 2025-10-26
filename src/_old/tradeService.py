import json

# ===========================
# Carregamento dos dados
# ===========================
with open("trades.json", "r") as f:
    trades = json.load(f)


for trade in trades.get("data", []):
    print(trade["porcentagemVariacao"])






