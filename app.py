import streamlit as st
import pickle
import pandas as pd
from pathlib import Path

model_path = Path(__file__).parent / "house_pipline.pkl"

with open(model_path, "rb") as file:
    model = pickle.load(file)

st.title("House Price Prediction")
st.write("Enter house details to predict the price.")

area = st.number_input(
    "Input area of House",
    min_value=100,
    max_value=4000,
    value=3500
)

bedrooms = st.number_input(
    "Input bedrooms of House",
    min_value=1,
    max_value=10,
    value=4
)

bathrooms = st.number_input(
    "Input bathrooms of House",
    min_value=1,
    max_value=10,
    value=3
)

age = st.number_input(
    "Input Age of House",
    min_value=0,
    max_value=100,
    value=2
)

location = st.radio(
    "Select Location",
    ["Ahmedabad", "Surat", "Vadodara"]
)


if st.button("Predict House Price"):

    new_house = pd.DataFrame({
        "Area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "age": [age],
        "location": [location]
    })

    response = model.predict(new_house)

    st.success(f"Predicted House Price: {response[0]:,.2f}")
