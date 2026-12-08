import joblib
import numpy as np
from src.processing.pre_processing import limpiar_texto


def predecir_sentimiento(opinion, modelo):
    opinion_preprocesada = limpiar_texto(opinion)
    prediccion = modelo.predict([opinion_preprocesada])[0]
    probabilidades = modelo.predict_proba([opinion_preprocesada])[0]

    probabilidades_limpias = {
        str(k): v
        for k, v in dict(zip(modelo.classes_, np.round(probabilidades, 3))).items()
    }

    return {
        "texto": opinion,
        "prediccion": prediccion,
        "probabilidades": probabilidades_limpias
    }


if __name__ == "__main__":
    modelo = joblib.load("Data/Models/tfidf_logistic_regression_optimized.pkl")

    ejemplo = "excellent customer service, they fixed my problem quickly"
    resultado = predecir_sentimiento(ejemplo, modelo)
    print(resultado)
