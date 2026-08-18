from pathlib import Path

import joblib
import pandas as pd

from app.schemas import ClienteRequest


# 1. Encontrar la ubicación del modelo
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "bank_marketing_pipeline.joblib"


# 2. Cargar el pipeline entrenado
pipeline = joblib.load(MODEL_PATH)


# 3. Función para realizar una predicción
def realizar_prediccion(cliente: ClienteRequest):

    # Convertir los datos recibidos a un DataFrame
    datos_cliente = pd.DataFrame(
        [cliente.model_dump()]
    )

    # Obtener la predicción: "yes" o "no"
    prediction = pipeline.predict(datos_cliente)[0]

    # Obtener las probabilidades
    probabilidades = pipeline.predict_proba(datos_cliente)[0]

    # Encontrar qué posición corresponde a la clase "yes"
    clases = pipeline.named_steps["modelo"].classes_
    indice_yes = list(clases).index("yes")

    # Obtener la probabilidad de que el cliente contrate
    probability = probabilidades[indice_yes]

    # Crear una clasificación sencilla para mostrar al usuario
    if prediction == "yes":
        classification = "Potencialmente interesado"
    else:
        classification = "Baja propensión"

    return {
    "prediction": str(prediction),
    "probability": float(probability),
    "classification": classification
}