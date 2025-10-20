import streamlit as st
import pandas as pd
import pickle

# Load trained model
with open("random_forest_model.pkl", "rb") as f:
    rf = pickle.load(f)

# Load LabelEncoders
with open("label_encoders.pkl", "rb") as f:
    le_dict = pickle.load(f)

st.title("Customer Churn Prediction")
st.write("Enter customer details to predict churn:")

# Input fields
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
tenure = st.number_input("Tenure (months)", min_value=0, value=8)
senior_citizen = st.selectbox("Senior Citizen", [0, 1])
contract = st.selectbox("Contract", le_dict['Contract'].classes_)

# Predict button
if st.button("Predict Churn"):
    # Prepare input DataFrame
    input_data = pd.DataFrame({
        'MonthlyCharges': [monthly_charges],
        'tenure': [tenure],
        'SeniorCitizen': [senior_citizen],
        'Contract': [contract]
    })

    # Encode categorical columns
    for col, le in le_dict.items():
        if col in input_data.columns:
            input_data[col] = le.transform(input_data[col])

    # Make prediction
    prediction = rf.predict(input_data)
    result = "Yes" if prediction[0] == 1 else "No"

    st.success(f"Churn Prediction: {result}")
