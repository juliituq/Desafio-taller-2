import joblib
import gradio as gr
from src.inference.inferencia import predecir_sentimiento

modelo = joblib.load("Data/Models/tfidf_logistic_regression_optimized.pkl")

def interfaz(texto):
    resultado = predecir_sentimiento(texto, modelo)
    return resultado.get("prediccion"), resultado.get("probabilidades", "{}")


demo = gr.Interface(
    theme=gr.Theme.from_hub("allenai/gradio-theme"),
    fn=interfaz,
    inputs=gr.Textbox(label="Opinión", lines=3, placeholder="Escribe un texto aquí..."),
    outputs=[
        gr.Label(label="Sentimiento predicho"),
        gr.JSON(label="Probabilidades del modelo")
    ],
    title="Análisis de sentimiento",
    description="Escribe un texto y el modelo clasificará su sentimiento como positivo, negativo o neutro."
)

demo.launch(server_name="127.0.0.1", server_port=7860, share=False)