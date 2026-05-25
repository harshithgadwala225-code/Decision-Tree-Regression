import streamlit as st
import pickle
import numpy as np

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))

st.title("Decision Tree Regression using Iris Dataset")

st.write("Enter flower measurements to predict Petal Width")

# User inputs
sepal_length = st.number_input("Sepal Length", min_value=0.0)
sepal_width = st.number_input("Sepal Width", min_value=0.0)
petal_length = st.number_input("Petal Length", min_value=0.0)

# Predict button
if st.button("Predict"):

    features = np.array([[sepal_length,
                          sepal_width,
                          petal_length]])

    prediction = model.predict(features)

    st.success(f"Predicted Petal Width: {prediction[0]:.2f}")
