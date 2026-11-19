import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import joblib
from pathlib import Path

train = pd.read_csv("Data/Splits/train.csv")
test = pd.read_csv("Data/Splits/test.csv")

X_train = train["texto_limpio"]
y_train = train["rating"]

X_test = test["texto_limpio"]
y_test = test["rating"]

Path("Data/Models").mkdir(parents=True, exist_ok=True)

def optimizar_modelo(modelo, hiperparametros, X_train, y_train):
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", modelo),
    ])
    grid_search = GridSearchCV(
        pipe, hiperparametros,
        cv=5, scoring="f1_macro", verbose=2, n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)
    print("Mejores hiperparámetros:", grid_search.best_params_)
    print("Mejor F1 macro (CV):", grid_search.best_score_)
    return grid_search

lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
grid_lr = optimizar_modelo(lr, {
    "clf__C": [0.01, 0.1, 1, 10],
    "clf__solver": ["lbfgs"],
}, X_train, y_train)

joblib.dump(grid_lr.best_estimator_, "Data/Models/tfidf_logistic_regression_optimized.pkl")

svm = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42)
grid_svm = optimizar_modelo(svm, [
    {"clf__penalty": ["l2"], "clf__loss": ["hinge", "squared_hinge"], "clf__C": np.linspace(0.01, 10)},
    {"clf__penalty": ["l1"], "clf__loss": ["squared_hinge"], "clf__dual": [False], "clf__C": [0.01, 0.1, 1, 10]},
], X_train, y_train)

joblib.dump(grid_svm.best_estimator_, "Data/Models/tfidf_svm_optimized.pkl")

nb = MultinomialNB()
grid_nb = optimizar_modelo(nb, {
    "clf__alpha": [0.01, 0.1, 0.5, 1, 2],
}, X_train, y_train)

joblib.dump(grid_nb.best_estimator_, "Data/Models/tfidf_naive_bayes_optimized.pkl")

print(classification_report(y_test, grid_lr.predict(X_test)))
print(classification_report(y_test, grid_svm.predict(X_test)))
print(classification_report(y_test, grid_nb.predict(X_test)))

