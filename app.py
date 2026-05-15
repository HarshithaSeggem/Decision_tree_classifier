import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("decision_tree_model.pkl", "rb"))

# App title
st.title("Iris Flower Prediction App")

st.write("Enter the flower measurements below")

# Input fields
sepal_length = st.number_input("Sepal Length")
sepal_width = st.number_input("Sepal Width")
petal_length = st.number_input("Petal Length")
petal_width = st.number_input("Petal Width")

# Predict button
if st.button("Predict"):

    # Convert inputs into array
    features = np.array([
        [sepal_length, sepal_width, petal_length, petal_width]
    ])

    # Prediction
    prediction = model.predict(features)

    # Flower names
    flower_names = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    # Display result
    st.success(
        "Predicted Flower is : " + flower_names[prediction[0]]
    )