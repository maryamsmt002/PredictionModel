import streamlit as st
import pickle
import numpy as np

st.title("My Prediction Model")
st.write("Enter the values below to get a prediction.")

# 1. Load the model
try:
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
except Exception as e:
    st.error(f"🚨 CRITICAL ERROR loading model: {e}")
    st.stop()

# 2. Input fields (matching your earlier screenshot)
feature1 = st.number_input("Enter Feature 1 (e.g., Age)", value=18.00)
feature2 = st.number_input("Enter Feature 2 (e.g., Income)", value=5000.00)
feature3 = st.number_input("Enter Feature 3 (e.g., Score)", value=85.00)

# 3. Prediction logic
if st.button("Predict"):
    # Create a 2D array for the model
    features = np.array([[feature1, feature2, feature3]])
    
    try:
        # Make prediction
        prediction = model.predict(features)
        st.success(f"The predicted result is: {prediction[0]}")
    except Exception as e:
        st.error(f"Error during prediction: {e}")
