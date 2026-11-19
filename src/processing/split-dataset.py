from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]

dataset = pd.read_csv(
    ROOT / "Data/Preprocessed/dataset_limpio.csv"
)

# Reservar el 20 % para test y el 80 % para entrenamiento
train, test = train_test_split(
    dataset,
    test_size=0.20,
    random_state=42,
    stratify=dataset["label"]
)

carpeta = ROOT / "Data/Splits"
carpeta.mkdir(parents=True, exist_ok=True)

train.to_csv(carpeta / "train.csv", index=False)
test.to_csv(carpeta / "test.csv", index=False)

for nombre, datos in [
    ("Entrenamiento", train),
    ("Test", test)
]:
    print(f"\n{nombre}: {len(datos)} reseñas")
    print(datos["label"].value_counts().sort_index())