import streamlit as st
import pickle
import pandas as pd

with open('C:\\Small Project\\house_pipline.pkl', "rb") as file:
    model = pickle.load(file)

st.header("House price Predict")
new_house = pd.DataFrame({
    "Area": [3500],
    "bedrooms": [4],
    "bathrooms": [3],
    "age": [2],
    "location": ["Surat"]
})

area = st.number_input(label="Input area of House", min_value=100, max_value=4000)
bedrooms = st.number_input(label="Input bedrooms of House")
bathrooms = st.number_input(label="Input bathrooms of House")
Age = st.number_input(label="Input Age of House")
location = st.radio('select location', ["Ahemdabad", "surat", "vadodara"])

new_house = pd.DataFrame({
    "Area": [area],
    "bedrooms": [bedrooms],
    "bathrooms": [bathrooms],
    "age": [Age],
    "location": [location]
})


response = model.predict(new_house)
print(response)
st.write(response)