from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

# Cargamos el modelo entrenado (pipeline completo: preprocesador + modelo)
model = joblib.load("modelo_rf_tunado.joblib")

# Definimos el esquema de entrada según tus variables del dataset
class SalaryRequest(BaseModel):
    work_year: int
    experience_level: str
    employment_type: str
    job_title: str
    salary_currency: str
    employee_residence: str
    remote_ratio: int
    company_location: str
    company_size: str

app = FastAPI()

@app.get("/")
def root():
    return {"status": "ok", "message": "API de salarios funcionando"}

@app.post("/predict")
def predict(request: SalaryRequest):
    # Convertir la entrada en DataFrame (1 fila)
    data = pd.DataFrame([request.dict()])

    # Usar el modelo para predecir (0 = bajo, 1 = medio, 2 = alto)
    pred = model.predict(data)[0]

    niveles = {0: "Bajo", 1: "Medio", 2: "Alto"}
    nivel_str = niveles.get(int(pred), "Desconocido")

    return {
        "prediccion_nivel": int(pred),
        "nivel_salario": nivel_str
    }
