from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.schemas import ClienteRequest, PrediccionResponse
from app.inference import realizar_prediccion


# Ruta base de la carpeta app
BASE_DIR = Path(__file__).resolve().parent

# Ruta de los archivos del frontend
STATIC_DIR = BASE_DIR / "static"


# Crear aplicación FastAPI
app = FastAPI(
    title="Bank Marketing Predictor",
    description="API para estimar la probabilidad de que un cliente contrate un depósito a plazo.",
    version="1.0"
)


# Servir archivos estáticos: CSS y JavaScript
app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)


# Mostrar el frontend
@app.get("/")
def inicio():
    return FileResponse(STATIC_DIR / "index.html")


# Endpoint sencillo para comprobar que la API está activa
@app.get("/health")
def health():
    return {
        "status": "ok"
    }


# Endpoint de predicción
@app.post("/predict", response_model=PrediccionResponse)
def predict(cliente: ClienteRequest):

    resultado = realizar_prediccion(cliente)

    return resultado