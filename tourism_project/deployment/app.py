import json
import os

import joblib
import pandas as pd
import streamlit as st

# The trained model sits next to this file (the GitHub Actions pipeline commits it here)
folder = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(folder, "best_tourism_model.joblib")
config_path = os.path.join(folder, "model_config.json")

st.title("Wellness Tourism Package Prediction")
st.write("Enter the customer details and click Predict to see if the customer is likely to buy the Wellness Tourism Package.")

if not os.path.exists(model_path):
    st.error("Model file not found. Run the GitHub Actions pipeline first so that it saves the trained model.")
    st.stop()

# Load the model and the decision threshold chosen during training
model = joblib.load(model_path)
threshold = 0.5
if os.path.exists(config_path):
    with open(config_path) as f:
        threshold = json.load(f)["decision_threshold"]

# Input fields: two per row
col1, col2 = st.columns(2)
age = col1.number_input("Age", 18, 100, 35)
gender = col2.selectbox("Gender", ["Male", "Female"])

col1, col2 = st.columns(2)
marital_status = col1.selectbox("Marital Status", ["Single", "Married", "Divorced"])
occupation = col2.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])

col1, col2 = st.columns(2)
designation = col1.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
monthly_income = col2.number_input("Monthly Income", 0, 1000000, 22000)

col1, col2 = st.columns(2)
city_tier = col1.selectbox("City Tier", [1, 2, 3])
passport = col2.selectbox("Has Passport?", ["Yes", "No"])

col1, col2 = st.columns(2)
own_car = col1.selectbox("Owns a Car?", ["Yes", "No"])
number_of_trips = col2.number_input("Trips per Year", 0, 50, 3)

col1, col2 = st.columns(2)
persons_visiting = col1.number_input("Persons Visiting", 1, 10, 3)
children_visiting = col2.number_input("Children Visiting (below 5)", 0, 10, 1)

col1, col2 = st.columns(2)
property_star = col1.selectbox("Preferred Hotel Stars", [3, 4, 5])
type_of_contact = col2.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])

col1, col2 = st.columns(2)
product_pitched = col1.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
duration_of_pitch = col2.number_input("Duration of Pitch (minutes)", 0, 300, 15)

col1, col2 = st.columns(2)
followups = col1.number_input("Number of Follow-ups", 0, 20, 4)
pitch_score = col2.slider("Pitch Satisfaction Score", 1, 5, 3)

# Put the inputs in a DataFrame with the same column names used for training
input_data = pd.DataFrame([{
    "Age": age,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "NumberOfPersonVisiting": persons_visiting,
    "NumberOfFollowups": followups,
    "PreferredPropertyStar": property_star,
    "NumberOfTrips": number_of_trips,
    "Passport": 1 if passport == "Yes" else 0,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": 1 if own_car == "Yes" else 0,
    "NumberOfChildrenVisiting": children_visiting,
    "MonthlyIncome": monthly_income,
    "TypeofContact": type_of_contact,
    "Occupation": occupation,
    "Gender": gender,
    "ProductPitched": product_pitched,
    "MaritalStatus": marital_status,
    "Designation": designation,
}])

if st.button("Predict"):
    probability = model.predict_proba(input_data)[0, 1]
    if probability >= threshold:
        st.success(f"Likely to buy the package (probability {probability:.0%})")
    else:
        st.warning(f"Unlikely to buy the package (probability {probability:.0%})")
