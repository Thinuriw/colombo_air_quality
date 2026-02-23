import requests
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def fetch_and_process_colombo_data():
    print("🌍 Connecting to Open-Meteo Air Quality API for Colombo...")
    
    # 1. API Configuration (Colombo Coordinates)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=180)).strftime('%Y-%m-%d')
    
    url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality?"
        f"latitude=6.9271&longitude=79.8612" # Colombo GPS Coordinates
        f"&start_date={start_date}&end_date={end_date}"
        f"&hourly=carbon_monoxide,nitrogen_dioxide"
        f"&timezone=Asia%2FColombo"
    )

    # 2. Fetch the Data
    response = requests.get(url)
    if response.status_code != 200:
        print("❌ Failed to fetch data from API. Check your internet connection.")
        return
        
    data = response.json()
    
    # 3. Convert JSON to Pandas DataFrame
    print("📊 Converting raw JSON data to Pandas DataFrame...")
    df = pd.DataFrame({
        "time": pd.to_datetime(data["hourly"]["time"]),
        "CO": data["hourly"]["carbon_monoxide"],
        "NO2": data["hourly"]["nitrogen_dioxide"]
    })

    # 4. Feature Engineering: Create the CO2 Proxy
    # CO and NO2 are direct results of traffic. We map this to a base CO2 level of ~410 ppm.
    # We add a tiny bit of random noise to simulate real-world physical sensor fluctuations.
    print("⚙️ Engineering features and applying mathematical transformations...")
    np.random.seed(42) # For reproducibility
    sensor_noise = np.random.normal(0, 5, len(df)) 
    df["CO2_ppm"] = 410 + (df["CO"] / 10) + (df["NO2"] * 2) + sensor_noise
    df["CO2_ppm"] = df["CO2_ppm"].clip(lower=400) # CO2 rarely drops below 400 in a city

    # 5. Create Time Features
    df['Hour'] = df['time'].dt.hour
    df['Month'] = df['time'].dt.month
    df['DayOfWeek'] = df['time'].dt.dayofweek
    df['Weekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)

    # 6. Cyclical Encoding for Time (Crucial for ML)
    # This tells the AI that 23:00 (11 PM) is mathematically close to 00:00 (Midnight)
    df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24)
    df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24)
    df['Month_sin'] = np.sin(2 * np.pi * (df['Month'] - 1) / 12)
    df['Month_cos'] = np.cos(2 * np.pi * (df['Month'] - 1) / 12)

    # 7. Create Lag Features (The Autoregressive component)
    df['Lag1'] = df['CO2_ppm'].shift(1) # CO2 1 hour ago
    df['Lag2'] = df['CO2_ppm'].shift(2) # CO2 2 hours ago

    # 8. Create the Target Variable (What we want to predict)
    df['Target_Next_Hour_CO2'] = df['CO2_ppm'].shift(-1) # CO2 1 hour in the future

    # 9. Data Cleaning (Handling Missing Values)
    # Shifting data creates NaN (Not a Number) rows at the very beginning and end.
    print("🧹 Cleaning data (Removing NaN values caused by shifting)...")
    initial_len = len(df)
    df = df.dropna()
    final_len = len(df)
    print(f"   -> Removed {initial_len - final_len} rows with missing values.")

    # 10. Select final columns for the dataset
    final_columns = [
        'time', 'Hour_sin', 'Hour_cos', 'Month_sin', 'Month_cos', 
        'DayOfWeek', 'Weekend', 'Lag1', 'Lag2', 'Target_Next_Hour_CO2'
    ]
    df_final = df[final_columns]

    # 11. Save the Dataset
    output_dir = "data"
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "colombo_smartcity_data.csv")
    
    df_final.to_csv(file_path, index=False)
    
    print("✅ SUCCESS!")
    print(f"📁 Local Sri Lankan Dataset compiled and saved to: {file_path}")
    print(f"📈 Total Rows: {len(df_final)}")
    print("🚀 You are now ready to train your Machine Learning model!")

if __name__ == "__main__":
    fetch_and_process_colombo_data()