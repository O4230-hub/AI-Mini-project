import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["MedHouseVal"] = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df.drop("MedHouseVal", axis=1))

model = LinearRegression()
model.fit(X_scaled, df["MedHouseVal"])

st.title("Housing Price Prediction App")

inputs = []
for feature in data.feature_names:
    inputs.append(st.number_input(feature, value=float(df[feature].mean())))

inputs = np.array(inputs).reshape(1, -1)
inputs_scaled = scaler.transform(inputs)

prediction = model.predict(inputs_scaled)[0]

st.subheader(f"Predicted House Price: ${prediction * 100000:.2f}")