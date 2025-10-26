import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, Tuple

# from backtest.preditor_xgb import predizer
from backtest.preditorService import preditorService


def json_response(handler: BaseHTTPRequestHandler, status: int, payload: Dict[str, Any]) -> None:
    data = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def read_json(handler: BaseHTTPRequestHandler) -> Tuple[Dict[str, Any], str]:
    try:
        length_header = handler.headers.get("Content-Length")
        if length_header is None:
            return {}, "Content-Length ausente"
        length = int(length_header)
        body = handler.rfile.read(length).decode("utf-8")
        # print(body)
        return json.loads(body), ""
    except json.JSONDecodeError as exc:
        return {}, f"JSON inválido: {exc}"
    except Exception as exc:  # noqa: BLE001
        return {}, f"Erro ao ler corpo: {exc}"


class PredictorHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler naming)
        if self.path == "/health":
            json_response(self, 200, {"status": "ok"})
        else:
            json_response(self, 404, {"error": "rota não encontrada"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/predict":
            json_response(self, 404, {"error": "rota não encontrada"})
            return

        data, err = read_json(self)
        if err:
            json_response(self, 400, {"error": err})
            return

        if not isinstance(data, dict):
            json_response(self, 400, {"error": "payload deve ser um objeto JSON"})
            return

        features = data.get("features")
        model_path = data.get("model_path")
        # print("features: ", features)
        # print("model_path: ", model_path)

        if not isinstance(features, dict):
            json_response(self, 400, {"error": "'features' deve ser um objeto"})
            return
        if not isinstance(model_path, list) or not model_path or not all(isinstance(p, str) for p in model_path):
            json_response(self, 400, {"error": "'model_path' deve ser uma lista de strings"})
            return

        try:
            prediction = preditorService(features, model_path)
        except Exception as exc:  # noqa: BLE001
            json_response(self, 500, {"error": f"falha na predição: {exc}"})
            return

        if prediction is None:
            json_response(self, 200, {"prediction": None, "ok": False})
        else:
            # Garantir tipo serializável
            try:
                if isinstance(prediction, list):
                    # Se for uma lista, converter cada elemento
                    prediction_value = [float(p) if p is not None else None for p in prediction]
                else:
                    prediction_value = float(prediction)
            except Exception:  # noqa: BLE001
                prediction_value = prediction
            json_response(self, 200, {"prediction": prediction_value, "ok": True})
            print("prediction: ", prediction_value)


def run_server() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port_str = os.environ.get("PORT", "8000")
    try:
        port = int(port_str)
    except ValueError:
        port = 8000

    server = HTTPServer((host, port), PredictorHandler)
    try:
        print(f"Servidor de predição iniciado em http://{host}:{port}")
        print("Rotas:")
        print("  GET  /health")
        print("  POST /predict  body: { 'features': {...}, 'model_path': '...'}")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()