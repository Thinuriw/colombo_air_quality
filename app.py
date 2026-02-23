import base64
import json
import joblib
import numpy as np
import streamlit as st
import os
import pandas as pd
import folium
from streamlit_folium import st_folium

# --- 1. CONFIGURATION & SETUP ---
ARTIFACTS_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "co2_model.joblib")
META_PATH = os.path.join(ARTIFACTS_DIR, "metadata.json")
FEATURES_PATH = os.path.join(ARTIFACTS_DIR, "feature_columns.json")

st.set_page_config(
    page_title="Colombo Air Quality",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- CUSTOM THEME: background image + readable overlay ---
# Prefer background.png (project root), then assets/colombo_skyline.png; else SVG fallback
BG_PATH = "background.png"
SKYLINE_PATH = os.path.join("assets", "colombo_skyline.png")
skyline_bg = "none"
for path in [BG_PATH, SKYLINE_PATH]:
    if os.path.exists(path):
        with open(path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
        skyline_bg = f'url("data:image/png;base64,{img_b64}")'
        break
if skyline_bg == "none":
    skyline_svg = (
        "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 140'%3E"
        "%3Crect fill='%23334155' opacity='.35' x='0' y='50' width='55' height='90'/%3E"
        "%3Crect fill='%23334155' opacity='.28' x='65' y='65' width='48' height='75'/%3E"
        "%3Crect fill='%23334155' opacity='.42' x='123' y='30' width='68' height='110'/%3E"
        "%3Crect fill='%23334155' opacity='.25' x='201' y='58' width='52' height='82'/%3E"
        "%3Crect fill='%23334155' opacity='.48' x='263' y='12' width='78' height='128'/%3E"
        "%3Crect fill='%23334155' opacity='.32' x='351' y='42' width='62' height='98'/%3E"
        "%3Crect fill='%23334155' opacity='.38' x='423' y='32' width='70' height='108'/%3E"
        "%3Crect fill='%23334155' opacity='.5' x='503' y='8' width='88' height='132'/%3E"
        "%3Crect fill='%23334155' opacity='.3' x='601' y='48' width='58' height='92'/%3E"
        "%3Crect fill='%23334155' opacity='.4' x='669' y='28' width='62' height='112'/%3E"
        "%3Crect fill='%23334155' opacity='.26' x='741' y='52' width='59' height='88'/%3E"
        "%3C/svg%3E"
    )
    skyline_bg = f'url("{skyline_svg}")'

st.markdown(
    f"""
    <style>
    /* Full-page background: image anchored at bottom, light gradient overlay for readability */
    .stApp {{
        min-height: 100vh;
        background: linear-gradient(180deg, rgba(255,255,255,0.94) 0%, rgba(248,250,252,0.88) 35%, rgba(241,245,249,0.6) 65%, rgba(226,232,240,0.25) 100%),
                    {skyline_bg};
        background-size: 100% 100%, cover;
        background-position: 0 0, center bottom;
        background-repeat: no-repeat, no-repeat;
        background-color: #f1f5f9;
    }}
    [data-testid="stAppViewContainer"] {{ background: transparent !important; }}
    [data-testid="stHeader"] {{ background: rgba(255, 255, 255, 0.85) !important; backdrop-filter: blur(8px); border-bottom: 1px solid rgba(0,0,0,0.06); }}
    /* Sidebar card only */
    section[data-testid="stSidebar"] {{ background: rgba(255, 255, 255, 0.75) !important; border-radius: 12px; padding: 1rem; border: 1px solid rgba(0,0,0,0.06); }}
    /* Remove big empty top bar: minimal top padding and hide any empty first block */
    [data-testid="block-container"] {{
        padding-top: 0.5rem !important;
        max-width: 100%;
    }}
    [data-testid="stVerticalBlock"]:first-of-type:empty,
    [data-testid="block-container"] > div:first-child:empty {{
        display: none !important;
    }}
    /* Metrics: white cards */
    [data-testid="stMetric"] {{
        background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
        padding: 1rem 1.25rem; border-radius: 12px;
        border: 1px solid rgba(0,0,0,0.08);
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    [data-testid="stMetric"]:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0,0,0,0.1);
    }}
    [data-testid="stMetric"] label {{ color: #1e293b !important; font-size: 0.9rem !important; font-weight: 600 !important; }}
    [data-testid="stMetric"] [data-testid="stMetricValue"] {{ color: #0f172a !important; font-weight: 700 !important; }}
    /* Help (?) icons – make clearly visible on white cards */
    [data-testid="stMetric"] a[href="javascript:void(0)"],
    [data-testid="stMetric"] button[aria-label],
    [data-testid="stMetric"] [role="button"],
    [data-testid="stMetric"] div[style*="flex"] > a,
    [data-testid="stMetric"] div[style*="flex"] > button {{
        color: #1d4ed8 !important;
        opacity: 1 !important;
    }}
    [data-testid="stMetric"] a svg, [data-testid="stMetric"] button svg,
    [data-testid="stMetric"] [role="button"] svg {{
        fill: #1d4ed8 !important;
        stroke: #1d4ed8 !important;
        color: #1d4ed8 !important;
    }}
    /* Same for inputs: visible help icons */
    div[data-testid="column"] a[href="javascript:void(0)"] svg,
    div[data-testid="column"] button svg,
    .stSlider a svg, .stSelectbox a svg, .stNumberInput a svg,
    [data-testid="stHorizontalBlock"] a svg {{
        fill: #1d4ed8 !important;
        stroke: #1d4ed8 !important;
    }}
    div[data-testid="column"] a[href="javascript:void(0)"],
    .stSlider a, .stSelectbox a, .stNumberInput a {{
        color: #1d4ed8 !important;
        opacity: 1 !important;
    }}
    /* Alerts – more prominent */
    [data-testid="stAlert"] {{ border-radius: 10px; border-width: 1px 1px 2px !important; }}
    /* Headers */
    h1 {{ color: #0f172a !important; font-weight: 700 !important; letter-spacing: -0.02em !important; }}
    h2, h3 {{ color: #1e293b !important; font-weight: 600 !important; }}
    p, span {{ color: #334155 !important; }}
    label {{ color: #1e293b !important; font-weight: 500 !important; }}
    /* Expander – readable content */
    [data-testid="stExpander"] {{ background: rgba(255, 255, 255, 0.9) !important; border-radius: 10px; border: 1px solid rgba(0,0,0,0.1) !important; }}
    [data-testid="stExpander"] [data-testid="stMarkdown"] {{ color: #1e293b !important; }}
    [data-testid="stExpander"] p, [data-testid="stExpander"] li {{ color: #334155 !important; font-weight: 400 !important; }}
    /* Inputs – prominent labels */
    .stSlider label, .stSelectbox label, .stNumberInput label {{ color: #1e293b !important; font-weight: 600 !important; }}
    div[data-testid="stSlider"] {{ background: rgba(248, 250, 252, 0.95); padding: 0.5rem; border-radius: 8px; border: 1px solid rgba(0,0,0,0.08); transition: background 0.2s; }}
    div[data-testid="stSlider"]:hover {{ background: rgba(241, 245, 249, 0.98); }}
    /* Risk badge */
    .risk-badge {{
        display: inline-flex; align-items: center; gap: 0.5rem;
        padding: 0.5rem 1rem; border-radius: 9999px; font-weight: 600; font-size: 0.95rem;
        border: 1px solid; box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    }}
    .risk-badge.good {{ background: linear-gradient(135deg, #a7f3d0 0%, #6ee7b7 100%); color: #065f46; border-color: #059669; font-weight: 700; }}
    .risk-badge.moderate {{ background: linear-gradient(135deg, #fed7aa 0%, #fdba74 100%); color: #9a3412; border-color: #ea580c; font-weight: 700; }}
    .risk-badge.critical {{ background: linear-gradient(135deg, #fca5a5 0%, #f87171 100%); color: #991b1b; border-color: #dc2626; font-weight: 700; }}
    /* Tip callout – more prominent */
    .tip-callout {{
        background: linear-gradient(135deg, #dbeafe 0%, #e0e7ff 100%);
        border: 1px solid #93c5fd; border-radius: 12px;
        padding: 1rem 1.25rem; margin: 0.75rem 0;
        color: #1e293b; font-size: 0.9rem; font-weight: 500;
    }}
    .tip-callout strong {{ color: #1d4ed8; font-weight: 700; }}
    /* Section subtitle – readable */
    .section-sub {{ color: #475569 !important; font-size: 0.9rem; font-weight: 500 !important; margin-top: -0.25rem; margin-bottom: 0.75rem; }}
    /* Captions and small text – readable */
    [data-testid="stCaptionContainer"] {{ color: #475569 !important; font-weight: 500 !important; }}
    /* Toggle label and its help icon */
    [data-testid="stHorizontalBlock"] label {{ color: #1e293b !important; font-weight: 600 !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --- 2. HELPER FUNCTIONS ---
def cyclic_encode_hour(hour: int):
    return np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)

def cyclic_encode_month(month: int):
    return np.sin(2 * np.pi * (month - 1) / 12), np.cos(2 * np.pi * (month - 1) / 12)

# --- 3. LOAD MODEL & CHECK ARTIFACTS ---
if not (os.path.exists(MODEL_PATH) and os.path.exists(META_PATH) and os.path.exists(FEATURES_PATH)):
    st.error("Model artifacts not found. Run `python model.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)
with open(META_PATH, "r") as f:
    meta = json.load(f)
with open(FEATURES_PATH, "r") as f:
    feature_cols = json.load(f)

# --- 4. HEADER ---
st.markdown("# Colombo Air Quality")
st.markdown(
    '<p class="section-sub">Next-hour CO₂ forecast from a local sensor and time of day. Adjust the inputs below to see how conditions change.</p>',
    unsafe_allow_html=True,
)

# --- 5. CONTROLS ROW ---
st.markdown("### Adjust forecast inputs")
st.caption("Use the sliders and dropdown to match current conditions. Hover over labels for details.")
t_col1, t_col2, t_col3, t_col4 = st.columns(4)
with t_col1:
    hour = st.slider(
        "Hour of day",
        0,
        23,
        17,
        help="Time of day affects traffic and ventilation. Rush hours often show higher CO₂.",
    )
with t_col2:
    dayofweek = st.selectbox(
        "Day of week",
        options=[0, 1, 2, 3, 4, 5, 6],
        format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x],
        index=4,
        help="Weekdays vs weekends change traffic patterns and predicted levels.",
    )
with t_col3:
    lag1 = st.number_input(
        "Reading now (ppm)",
        value=850.0,
        step=10.0,
        min_value=300.0,
        max_value=2500.0,
        help="Current CO₂ reading from the sensor. Typical outdoor: 400–500 ppm; busy areas can exceed 800 ppm.",
    )
with t_col4:
    lag2 = st.number_input(
        "Reading 1 hr ago (ppm)",
        value=800.0,
        step=10.0,
        min_value=300.0,
        max_value=2500.0,
        help="Sensor value from the previous hour. Helps the model capture recent trends.",
    )

month = 6
weekend = 1 if dayofweek >= 5 else 0

# --- 6. POLICY SIMULATOR ---
simulate_policy = st.toggle(
    "Simulate intervention: 20% emission drop (e.g. heavy-vehicle ban)",
    help="See how a hypothetical 20% drop in local emissions would change the next-hour forecast.",
)

if simulate_policy:
    active_lag1 = lag1 * 0.8
else:
    active_lag1 = lag1

# --- 7. PREDICTION ---
hour_sin, hour_cos = cyclic_encode_hour(hour)
month_sin, month_cos = cyclic_encode_month(month)

row = {
    "Hour_sin": hour_sin,
    "Hour_cos": hour_cos,
    "Month_sin": month_sin,
    "Month_cos": month_cos,
    "DayOfWeek": float(dayofweek),
    "Weekend": float(weekend),
    "Lag1": float(active_lag1),
    "Lag2": float(lag2),
}

X_input = pd.DataFrame([row], columns=feature_cols)
pred = float(model.predict(X_input)[0])

# --- 8. RISK & ALERT ---
if pred >= 1000:
    risk_level = "Critical"
    pin_color = "red"
    alert_msg = "CO₂ above 1,000 ppm. ASHRAE health warning: cognitive impact possible. Consider closing school windows in Colombo 07."
elif pred >= 700:
    risk_level = "Moderate"
    pin_color = "orange"
    alert_msg = "Elevated CO₂. Sensitive groups should limit prolonged exposure near busy roads."
else:
    risk_level = "Good"
    pin_color = "green"
    alert_msg = "CO₂ within a comfortable range for outdoor air in this area."

# --- 9. MAIN LAYOUT: alert + metrics (no map here) ---
alert_col, _ = st.columns([2, 1])
with alert_col:
    if pred >= 1000:
        st.error(alert_msg)
    elif pred >= 700:
        st.warning(alert_msg)
    else:
        st.success(alert_msg)

# Risk badge (styled)
badge_class = "critical" if risk_level == "Critical" else ("moderate" if risk_level == "Moderate" else "good")
st.markdown(
    f'<div class="risk-badge {badge_class}" title="Based on ASHRAE guidelines: &lt;700 ppm Good, 700–1000 Moderate, &gt;1000 Critical">Risk level: {risk_level}</div>',
    unsafe_allow_html=True,
)
st.write("")

m1, m2, m3 = st.columns(3)
with m1:
    if simulate_policy:
        base_row = row.copy()
        base_row["Lag1"] = float(lag1)
        base_pred = float(model.predict(pd.DataFrame([base_row], columns=feature_cols))[0])
        saved_co2 = base_pred - pred
        st.metric(
            "Next-hour CO₂ (forecast)",
            f"{pred:.0f} ppm",
            delta=f"−{saved_co2:.0f} ppm with intervention",
            delta_color="inverse",
            help="Predicted CO₂ one hour from now. Lower is better; <700 ppm is generally comfortable.",
        )
    else:
        st.metric(
            "Next-hour CO₂ (forecast)",
            f"{pred:.0f} ppm",
            help="Predicted CO₂ one hour from now. Based on current inputs and the trained model.",
        )
with m2:
    st.metric(
        "Risk level",
        risk_level,
        help="Good: <700 ppm. Moderate: 700–1000 ppm. Critical: >1000 ppm (ASHRAE health guidance).",
    )
with m3:
    st.metric(
        "Sensor (now)",
        f"{lag1:.0f} ppm",
        help="The current CO₂ reading you entered. This is the main driver of the next-hour forecast.",
    )

# Quick tip callout
st.markdown(
    """
    <div class="tip-callout">
        <strong>Tip:</strong> Turn on "Simulate intervention" to see how a 20% emission drop would change the forecast.
        Use the map below to see where the sensor is located (Cinnamon Gardens, Colombo 07).
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 10. HOW IT WORKS ---
st.markdown("### How this forecast works")
with st.expander("Understanding the model", expanded=False):
    st.markdown("- **Inputs:** Current and previous hour sensor readings (Lag1, Lag2), hour of day, day of week.")
    st.markdown("- **Output:** Predicted CO₂ one hour ahead (ppm).")
    st.markdown("- **Thresholds:** Below 700 ppm = Good, 700–1000 = Moderate, above 1000 = Critical (ASHRAE-style guidance).")

# --- 11. MAP: optional, for “where is the sensor?” ---
with st.expander("Sensor location on map (Cinnamon Gardens, Colombo 07)", expanded=False):
    st.caption("Click the marker to see the current forecast. Drag the map to explore the area.")
    m = folium.Map(location=[6.9150, 79.8650], zoom_start=14)
    popup_html = f"<b>Cinnamon Gardens sensor</b><br>Next-hour CO₂: <b>{pred:.0f} ppm</b><br>Risk: {risk_level}"
    folium.Marker(
        [6.9150, 79.8650],
        popup=folium.Popup(popup_html, max_width=280),
        tooltip="Click for forecast details — Cinnamon Gardens, Colombo 07",
        icon=folium.Icon(color=pin_color, icon="cloud"),
    ).add_to(m)
    st_folium(m, use_container_width=True, height=320)
