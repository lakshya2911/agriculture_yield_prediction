import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from pathlib import Path


@st.cache_resource
def train_model():
    df = pd.read_csv(Path(__file__).parent / "crop_yield.csv.gz")
    x = df[["Region","Soil_Type","Crop","Rainfall_mm","Temperature_Celsius","Fertilizer_Used","Irrigation_Used","Weather_Condition","Days_to_Harvest"]]
    y = df["Yield_tons_per_hectare"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.2)

    encoder = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), ["Region","Soil_Type","Crop","Weather_Condition"]),
        remainder="passthrough"
    )
    model = make_pipeline(encoder, LinearRegression())
    model.fit(x_train, y_train)
    prediction = model.predict(x_test)

    r2 = r2_score(y_test, prediction)
    mea = mean_absolute_error(y_test, prediction)
    return model, x.columns, r2, mea


model, columns, r2, mea = train_model()

st.set_page_config(page_title="Crop Yield Predictor", page_icon="🌾")
st.title("🌾 Crop Yield Predictor")
st.caption(f"Model accuracy (R²): {r2:.3f}  |  Average error: {mea:.2f} tons/hectare")

left, right = st.columns(2)

with left:
    region = st.selectbox("Region", ["North", "South", "East", "West"])
    soil_type = st.selectbox("Soil type", ["Sandy", "Clay", "Loam", "Silt", "Peaty", "Chalky"])
    crop = st.selectbox("Crop", ["Cotton", "Rice", "Barley", "Soybean", "Wheat", "Maize"])
    weather = st.selectbox("Weather condition", ["Cloudy", "Rainy", "Sunny"])

with right:
    rainfall_mm = st.slider("Rainfall (mm)", 100, 1000, 550)
    temperature_celsius = st.slider("Temperature (°C)", 15.0, 40.0, 27.5)
    days_to_harvest = st.slider("Days to harvest", 60, 149, 104)
    fertilizer_used = st.checkbox("Fertilizer used")
    irrigation_used = st.checkbox("Irrigation used")

if st.button("Predict yield", type="primary"):
    new_data = pd.DataFrame(
        [[region, soil_type, crop, rainfall_mm, temperature_celsius,
          fertilizer_used, irrigation_used, weather, days_to_harvest]],
        columns=columns
    )
    new_prediction = model.predict(new_data)[0]
    st.success(f"Predicted yield: {new_prediction:.2f} tons per hectare")

