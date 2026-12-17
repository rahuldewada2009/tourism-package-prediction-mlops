"""
Streamlit app: Wellness Tourism Package purchase prediction for "Visit with Us".

Loads the model that the GitHub Actions pipeline committed to this folder,
collects customer details, stores them in a DataFrame and predicts whether the
customer is likely to purchase the Wellness Tourism Package.
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "best_tourism_model.joblib")
CONFIG_PATH = os.path.join(APP_DIR, "model_config.json")

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon=":palm_tree:", layout="centered")


@st.cache_resource
def load_model():
    """Load the trained pipeline committed to the repository (cached across sessions)."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    return {"decision_threshold": 0.5}


st.title("Wellness Tourism Package: Purchase Prediction")
st.write("Enter the customer's details to estimate how likely they are to buy the new "
         "**Wellness Tourism Package** before the sales team contacts them.")

if not os.path.exists(MODEL_PATH):
    st.error("Model file not found. Run the GitHub Actions pipeline so it commits "
             "`best_tourism_model.joblib` to `tourism_project/deployment/`.")
    st.stop()

model = load_model()
config = load_config()
threshold = float(config.get("decision_threshold", 0.5))

with st.form("customer_form"):
    st.subheader("Customer details")
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", min_value=18, max_value=100, value=35, step=1)
    gender = c2.selectbox("Gender", ["Male", "Female"])
    marital_status = c1.selectbox("Marital status", ["Single", "Married", "Divorced", "Unmarried"])
    occupation = c2.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    designation = c1.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    monthly_income = c2.number_input("Monthly income", min_value=0, max_value=1_000_000, value=22000, step=500)
    city_tier = c1.selectbox("City tier", [1, 2, 3], help="Tier 1 > Tier 2 > Tier 3")
    passport = c2.selectbox("Holds a valid passport?", ["Yes", "No"])
    own_car = c1.selectbox("Owns a car?", ["Yes", "No"])
    number_of_trips = c2.number_input("Average trips per year", min_value=0, max_value=50, value=3, step=1)
    persons_visiting = c1.number_input("Number of persons visiting", min_value=1, max_value=10, value=3, step=1)
    children_visiting = c2.number_input("Children (below 5) visiting", min_value=0, max_value=10, value=1, step=1)
    property_star = c1.selectbox("Preferred hotel star rating", [3, 4, 5])

    st.subheader("Sales interaction details")
    c3, c4 = st.columns(2)
    type_of_contact = c3.selectbox("Type of contact", ["Self Enquiry", "Company Invited"])
    product_pitched = c4.selectbox("Product pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    duration_of_pitch = c3.number_input("Duration of pitch (minutes)", min_value=0, max_value=300, value=15, step=1)
    followups = c4.number_input("Number of follow-ups", min_value=0, max_value=20, value=4, step=1)
    pitch_score = c3.slider("Pitch satisfaction score", min_value=1, max_value=5, value=3)

    submitted = st.form_submit_button("Predict purchase likelihood")

# Save the inputs into a DataFrame with exactly the columns used for training
input_df = pd.DataFrame([{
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

if submitted:
    st.subheader("Input summary")
    st.dataframe(input_df, hide_index=True)

    probability = float(model.predict_proba(input_df)[0, 1])
    if probability >= threshold:
        st.success(f"Likely to PURCHASE the Wellness Tourism Package "
                   f"(probability {probability:.1%}). Recommended: prioritise this customer for contact.")
    else:
        st.warning(f"Unlikely to purchase (probability {probability:.1%}). "
                   "Recommended: lower priority or a different offer.")
    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(f"Decision threshold: {threshold:.2f} (tuned on training data to maximise F1).")
