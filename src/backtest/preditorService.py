from .preditor_xgb import predizer

def preditorService(features, model_path):

    # INSERT_YOUR_CODE
    # Considera que model_path2 é uma lista de caminhos de modelo
    results = []
    for path in model_path:
        result = predizer(features, path)
        results.append(result)
    return results
    # return predizer(features, model_path)