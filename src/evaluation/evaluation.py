import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import load_npz
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils import resample


def cargar_dataset(dataset_path, nombre_predictor, etiquetas_path):
    if dataset_path.endswith(".npz"):
        X = load_npz(dataset_path)
    elif dataset_path.endswith(".npy"):
        X = np.load(dataset_path)
    etiquetas = pd.read_csv(etiquetas_path)
    y = etiquetas[nombre_predictor]
    return X, y

def evaluar(modeloo, X_test, y_test, nombre):
    modelo = joblib.load(modeloo)
    print("Modelo:", nombre)
    print("Características del modelo:", modelo.n_features_in_)
    print("Características de X_test:", X_test.shape[1])
    y_pred = modelo.predict(X_test)
    print(f"\n=== {nombre} ===")
    print(classification_report(y_test, y_pred, digits=3, zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=modelo.classes_)
    ConfusionMatrixDisplay(cm, display_labels=modelo.classes_).plot(cmap="Blues")
    plt.title(f"Matriz de confusión - {nombre}")
    plt.show()
    plt.close()

    return f1_score(y_test, y_pred, average="macro")


datasets_test = {
    "dataset_bow_unigram": "Data/Final/bow_result_unigram_test.npz",
    "bow_result_unigram_bigram_train": "Data/Final/bow_result_unigram_bigram_test.npz",
    "tfidf_result_unigram_train": "Data/Final/tfidf_result_unigram_test.npz",
    "tfidf_result_unigram_bigram_train": "Data/Final/tfidf_result_unigram_bigram_test.npz", 
    "train_w2v_cbow": "Data/Final/test_w2v_cbow.npy", 
    "train_w2v_skipgram": "Data/Final/test_w2v_skipgram.npy", 
}
etiquetas_dataset = "Data/Splits/test.csv"
columna_y = "rating"
modelos = {
    "bow_result_unigram_bigram_train_naive_bayes": "Data/models/bow_result_unigram_bigram_train_naive_bayes.pkl",
    "bow_result_unigram_bigram_train_regresión_logística": "Data/models/bow_result_unigram_bigram_train_regresión_logística.pkl",
    "bow_result_unigram_bigram_train_svm_lineal": "Data/models/bow_result_unigram_bigram_train_svm_lineal.pkl",
    "dataset_bow_unigram_naive_bayes": "Data/models/dataset_bow_unigram_naive_bayes.pkl",
    "dataset_bow_unigram_regresión_logística": "Data/models/dataset_bow_unigram_regresión_logística.pkl",
    "dataset_bow_unigram_svm_lineal": "Data/models/dataset_bow_unigram_svm_lineal.pkl",
    "tfidf_result_unigram_bigram_train_naive_bayes": "Data/models/tfidf_result_unigram_bigram_train_naive_bayes.pkl",
    "tfidf_result_unigram_bigram_train_regresión_logística": "Data/models/tfidf_result_unigram_bigram_train_regresión_logística.pkl",
    "tfidf_result_unigram_bigram_train_svm_lineal": "Data/models/tfidf_result_unigram_bigram_train_svm_lineal.pkl",
    "tfidf_result_unigram_train_naive_bayes": "Data/models/tfidf_result_unigram_train_naive_bayes.pkl",
    "tfidf_result_unigram_train_regresión_logística": "Data/models/tfidf_result_unigram_train_regresión_logística.pkl",
    "tfidf_result_unigram_train_svm_lineal": "Data/models/tfidf_result_unigram_train_svm_lineal.pkl",
    "train_w2v_cbow_regresión_logística": "Data/models/train_w2v_cbow_regresión_logística.pkl",
    "train_w2v_cbow_svm_lineal": "Data/models/train_w2v_cbow_svm_lineal.pkl",
    "train_w2v_skipgram_regresión_logística": "Data/models/train_w2v_skipgram_regresión_logística.pkl",
    "train_w2v_skipgram_svm_lineal": "Data/models/train_w2v_skipgram_svm_lineal.pkl",
    }
modelos_por_dataset = {
    "dataset_bow_unigram": [
        "dataset_bow_unigram_naive_bayes",
        "dataset_bow_unigram_regresión_logística",
        "dataset_bow_unigram_svm_lineal",
    ],
    "bow_result_unigram_bigram_train": [
        "bow_result_unigram_bigram_train_naive_bayes",
        "bow_result_unigram_bigram_train_regresión_logística",
        "bow_result_unigram_bigram_train_svm_lineal",
    ],
    "tfidf_result_unigram_train": [
        "tfidf_result_unigram_train_naive_bayes",
        "tfidf_result_unigram_train_regresión_logística",
        "tfidf_result_unigram_train_svm_lineal",
    ],
    "tfidf_result_unigram_bigram_train": [
        "tfidf_result_unigram_bigram_train_naive_bayes",
        "tfidf_result_unigram_bigram_train_regresión_logística",
        "tfidf_result_unigram_bigram_train_svm_lineal",
    ],
    "train_w2v_cbow": [
        "train_w2v_cbow_regresión_logística",
        "train_w2v_cbow_svm_lineal",
    ],
    "train_w2v_skipgram": [
        "train_w2v_skipgram_regresión_logística",
        "train_w2v_skipgram_svm_lineal",
    ],
}

for nombre, ruta in datasets_test.items():
    X, y = cargar_dataset(ruta, columna_y, etiquetas_dataset)
    for nombre_modelo in modelos_por_dataset[nombre]:
        evaluar(modelos[nombre_modelo], X, y, nombre_modelo)
