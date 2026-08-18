import joblib
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix


# 1. Cargar el dataset
df = pd.read_csv("data/bank.csv", sep=";")


# 2. Seleccionar las variables predictoras
variables = [
    "age",
    "job",
    "marital",
    "education",
    "balance",
    "housing",
    "loan",
    "campaign"
]


# 3. Separar variables predictoras X y variable objetivo y
X = df[variables]
y = df["y"]


# 4. Dividir los datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 5. Definir variables numéricas
variables_numericas = [
    "age",
    "balance",
    "campaign"
]


# 6. Definir variables categóricas
variables_categoricas = [
    "job",
    "marital",
    "education",
    "housing",
    "loan"
]


# 7. Crear el preprocesamiento
preprocesador = ColumnTransformer(
    transformers=[
        (
            "numericas",
            StandardScaler(),
            variables_numericas
        ),
        (
            "categoricas",
            OneHotEncoder(handle_unknown="ignore"),
            variables_categoricas
        )
    ]
)


# 8. Crear el pipeline
# 8. Crear el pipeline
pipeline = Pipeline(
    steps=[
        ("preprocesamiento", preprocesador),
        ("modelo", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ]
)


# 9. Entrenar el pipeline
pipeline.fit(X_train, y_train)

print("Datos de entrenamiento:")
print(X_train.shape)

print("\nDatos de prueba:")
print(X_test.shape)

print("\nPipeline entrenado correctamente.")

# 10. Realizar predicciones con los datos de prueba
y_pred = pipeline.predict(X_test)

print("\nPredicciones realizadas por el modelo:")
print(pd.Series(y_pred).value_counts())

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred, labels=["no", "yes"]))

# 11. Calcular métricas de evaluación
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="yes",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="yes"
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="yes"
)

# 12. Mostrar resultados
print("\nMétricas del modelo:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# 13. Guardar el pipeline entrenado

models_dir = Path("models")
models_dir.mkdir(exist_ok=True)

ruta_modelo = models_dir / "bank_marketing_pipeline.joblib"

joblib.dump(pipeline, ruta_modelo)

print("\nModelo guardado correctamente en:")
print(ruta_modelo)