from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Colombo Smart City API", description="API for predicting CO2 levels")

# Load the trained model
model_path = os.path.join("artifacts", "co2_model.joblib")
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    model = None

# Define the input data structure
class SensorData(BaseModel):
    Hour_sin: float
    Hour_cos: float
    Month_sin: float
    Month_cos: float
    DayOfWeek: int
    Weekend: int
    Lag1: float
    Lag2: float

@app.get("/")
def home():
    return {"message": "Colombo Smart City AI is running live!"}

@app.post("/predict")
def predict_co2(data: SensorData):
    if model is None:
        return {"error": "Model not found. Please train the model first."}
    
    # Convert input data to a DataFrame format the model expects
    input_df = pd.DataFrame([data.dict()])
    
    # Make prediction
    prediction = model.predict(input_df)[0]
    
    return {
        "status": "success",
        "predicted_co2_ppm": round(prediction, 2),
        "risk_level": "CRITICAL" if prediction > 1000 else "MODERATE" if prediction > 800 else "SAFE"
    }
