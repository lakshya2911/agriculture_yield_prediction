import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

df = pd.read_csv("crop_yield.csv")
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
print("the variation is=", r2)
print("the average mean error is=", mea)

region = input("Enter your region: North/South/East/West : ")
soil_type = input("Enter soil type: Sandy/Clay/Loam/Silt/Peaty/Chalky : ")
crop = input("Enter crop name: Cotton/Rice/Barley/Soybean/Wheat/Maize : ")
rainfall_mm = float(input("Enter rainfall (mm): 100 mm to 1000 mm :  "))
temperature_Celsius = float(input("Enter temperature (°C): "))
fertilizer_Used = int(input("Fertilizer used (1 for Yes, 0 for No) : "))
irrigation_Used = int(input("Irrigation used (1 for Yes, 0 for No) : "))
Weather_Condition = input("Enter weather condition: Cloudy/Rainy/Sunny : ")
days_to_Harvest = float(input("Enter days to harvest: 2 months to 5 months in days : "))

new_data = pd.DataFrame([[region, soil_type, crop, rainfall_mm, temperature_Celsius,
                          fertilizer_Used, irrigation_Used, Weather_Condition, days_to_Harvest]],
                        columns=x.columns)

new_prediction = model.predict(new_data)
print("yield for the given data will be==", new_prediction[0])
