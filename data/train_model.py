import pandas as pd
import numpy as np
import os
import json
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap

def train_and_evaluate_model():
    print("🧠 Starting Step 2: Model Training & XAI Validation")
    
    # --- ROBUST PATH RESOLUTION ---
    # This ensures the script finds your files whether it's saved in the root folder OR the 'data' folder.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.basename(script_dir) == "data":
        project_root = os.path.dirname(script_dir) # Go up one level to the main folder
    else:
        project_root = script_dir # Already in the main folder
        
    data_path = os.path.join(project_root, "data", "colombo_smartcity_data.csv")
    artifacts_dir = os.path.join(project_root, "artifacts")
    plots_dir = os.path.join(project_root, "plots")
    # ------------------------------
    
    # 1. Load the compiled Sri Lankan Dataset
    if not os.path.exists(data_path):
        print(f"❌ Error: Dataset not found at {data_path}. Please run data_collector.py first.")
        return

    df = pd.read_csv(data_path)
    print(f"✅ Loaded dataset with {len(df)} records.")

    # 2. Define Features (X) and Target (y)
    feature_cols = [
        'Hour_sin', 'Hour_cos', 'Month_sin', 'Month_cos', 
        'DayOfWeek', 'Weekend', 'Lag1', 'Lag2'
    ]
    target_col = 'Target_Next_Hour_CO2'

    X = df[feature_cols]
    y = df[target_col]

    # 3. Train / Test Split (80% Training, 20% Testing)
    # This validates the model on unseen data, a strict assignment requirement.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"📊 Data Split: {len(X_train)} Training samples, {len(X_test)} Testing samples.")

    # 4. Initialize and Train the Model (Random Forest)
    # JUSTIFICATION: Random Forest handles non-linear urban traffic data perfectly 
    # and is robust against noisy sensor data via ensemble averaging.
    print("⚙️ Training Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=100,      # Number of trees
        max_depth=10,          # Prevents overfitting
        random_state=42,
        n_jobs=-1              # Uses all CPU cores for speed
    )
    model.fit(X_train, y_train)

    # 5. Evaluate the Model (Performance Metrics)
    print("\n📈 --- PERFORMANCE METRICS ---")
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print(f"Mean Absolute Error (MAE): {mae:.2f} ppm (Avg error margin)")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f} ppm (Penalizes large errors)")
    print(f"R-Squared (R²): {r2:.4f} (Closer to 1.0 means perfect prediction)")
    print("------------------------------\n")

    # 6. Explainable AI (XAI) using SHAP
    print("🔍 Generating Explainable AI (XAI) SHAP values...")
    # TreeExplainer is highly optimized for Random Forest models
    explainer = shap.TreeExplainer(model)
    
    # Calculate SHAP values for a sample of the test set to save time
    X_test_sample = X_test.sample(n=min(500, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(X_test_sample)

    # Save the SHAP Summary Plot as an image for your presentation
    os.makedirs(plots_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_sample, show=False)
    plt.title("SHAP Feature Importance (Colombo Smart City AI)")
    plt.tight_layout()
    plot_path = os.path.join(plots_dir, "shap_summary.png")
    plt.savefig(plot_path)
    print(f"✅ XAI SHAP plot saved to: {plot_path} (USE THIS IN YOUR VIDEO!)")

    # 7. Save Model Artifacts for the Front-End Dashboard (Bonus Marks Setup)
    print("\n💾 Saving model artifacts for the Streamlit Dashboard...")
    os.makedirs(artifacts_dir, exist_ok=True)
    
    joblib.dump(model, os.path.join(artifacts_dir, "co2_model.joblib"))
    
    with open(os.path.join(artifacts_dir, "feature_columns.json"), "w") as f:
        json.dump(feature_cols, f)
        
    with open(os.path.join(artifacts_dir, "metadata.json"), "w") as f:
        json.dump({
            "model_type": "Random Forest Regressor",
            "metrics": {"MAE": mae, "RMSE": rmse, "R2": r2}
        }, f)
        
    print("✅ All artifacts saved. Step 2 is COMPLETE.")
    print("🚀 You are now ready to run your Streamlit Command Center Dashboard!")

if __name__ == "__main__":
    train_and_evaluate_model()