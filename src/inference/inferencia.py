import joblib
import numpy as np

try:
    from ..processing.pre_processing import limpiar_texto
except ImportError:
    try:
        from src.processing.pre_processing import limpiar_texto
    except ImportError:
        from Desafio_taller_2.processing.pre_processing import limpiar_texto

def predecir_sentimiento(opinion, vectorizador, modelo):
    opinion_preprocesada = limpiar_texto(opinion)
    vector = vectorizador.transform([opinion_preprocesada])
    prediccion = modelo.predict(vector)[0]
    probabilidades = modelo.predict_proba(vector)[0]
    probabilidades_limpias = {str(k): v for k, v in dict(zip(modelo.classes_, np.round(probabilidades, 3))).items()}
    return {"texto": opinion, "prediccion": prediccion, "probabilidades": probabilidades_limpias}

if __name__ == "__main__":
    vectorizador = joblib.load("data/models/lr_vectorizer.pkl")
    modelo = joblib.load("data/models/lr_classifier.pkl")
    ejemplo = "excellent customer service, they fixed my problem quickly"
    resultado = predecir_sentimiento(ejemplo, vectorizador, modelo)
    print(resultado)