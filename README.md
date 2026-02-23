# Colombo Air Quality

Next-hour CO₂ forecast for Colombo using a local sensor proxy (from Open-Meteo air quality API) and time features. Includes a Streamlit dashboard, FastAPI endpoint, and optional SHAP explainability.

---

## Prerequisites

- **Python 3.9+**
- **pip** (or conda)

---

## How to run the project

### 1. Clone and go into the project

```bash
git clone <your-repo-url>
cd colombo_air_quality
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv venv
source venv/bin/activate          # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Get the data

Fetch Colombo air-quality data (CO/NO₂) and build the CO₂ proxy dataset:

```bash
python data_collector.py
```

This creates **`data/colombo_smartcity_data.csv`**.

### 4. Train the model

Train the model and save artifacts (model, feature list, metadata, SHAP plot):

```bash
python data/train_model.py
```

This creates the **`artifacts/`** folder (`co2_model.joblib`, `metadata.json`, `feature_columns.json`, `shap_summary.png`).

**Alternative:** You can use **`model.py`** instead if you have a CSV with columns like `Time` and `CO2`; adjust paths in the script and run:

```bash
python model.py
```

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## Optional: Run the API

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

- Docs: **http://localhost:8000/docs**
- POST **/predict** with JSON body (e.g. `Hour_sin`, `Hour_cos`, `Month_sin`, `Month_cos`, `DayOfWeek`, `Weekend`, `Lag1`, `Lag2`) to get a next-hour CO₂ prediction.

---

## Optional: Run with Docker

Build and run the Streamlit app in a container (ensure **artifacts/** and **data/** are present or the image includes them):

```bash
docker build -t colombo-air-quality .
docker run -p 8501:8501 colombo-air-quality
```

Then open **http://localhost:8501**.

---

## Optional: SHAP explainability

Generate the SHAP summary plot from the trained model and training data:

```bash
python xai.py
```

(Requires `artifacts/` and a compatible training CSV as used in `xai.py`.)

---

## Project structure

| Path | Description |
|------|-------------|
| `app.py` | Streamlit dashboard (forecast inputs, risk level, map) |
| `api.py` | FastAPI prediction endpoint |
| `data_collector.py` | Fetches Open-Meteo data, builds CO₂ proxy, saves CSV |
| `data/train_model.py` | Trains model, writes artifacts and SHAP plot |
| `model.py` | Configurable training script (alternate to train_model.py) |
| `xai.py` | SHAP summary plot from trained model |
| `artifacts/` | Trained model and metadata (created by training) |
| `data/` | Dataset CSV (created by data_collector.py) |

---

## License

Use as you like; credit the data source (Open-Meteo) if you redistribute.
