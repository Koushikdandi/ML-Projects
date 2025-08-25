import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.utils import load_object # Make sure your utils file is accessible

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Health Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. LOAD MODELS AND DATA ---
@st.cache_resource
def load_prediction_assets():
    """Loads the ML model and preprocessor from disk."""
    model = load_object("artifacts/model.pkl")
    preprocessor = load_object("artifacts/preprocessor.pkl")
    return model, preprocessor

# Execute the loading function
try:
    model, preprocessor = load_prediction_assets()
except Exception as e:
    st.error(f"Error loading assets: {e}")
    st.stop()

# --- (Data definitions remain the same) ---
diseases = [
    "HeartDisease", "Diabetes", "Hypertension", "Asthma", "KidneyDisease", 
    "LiverDisease", "Cancer", "Obesity", "Arthritis", "COPD", "MentalHealthIssue"
]
recommendation_map = {
    "HeartDisease": "Reduce salt intake, exercise regularly, and avoid smoking.",
    "Diabetes": "Maintain a balanced diet with low sugar and exercise daily.",
    "Hypertension": "Monitor blood pressure and reduce sodium in diet.",
    "Asthma": "Avoid allergens and keep an inhaler handy.",
    "KidneyDisease": "Stay hydrated and avoid excessive salt/protein.",
    "LiverDisease": "Avoid alcohol and maintain a healthy weight.",
    "Cancer": "Get regular screenings and eat antioxidant-rich foods.",
    "Obesity": "Adopt a calorie-controlled diet and increase physical activity.",
    "Arthritis": "Do low-impact exercises and maintain a healthy weight.",
    "COPD": "Quit smoking and do breathing exercises.",
    "MentalHealthIssue": "Practice stress management, meditation, or seek counseling."
}

# --- 3. HELPER FUNCTION FOR GAUGE CHART ---
def create_gauge_chart(value, title):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = value * 100,
        number = {'suffix': '%', 'font': {'size': 24}},
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title, 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'lightgreen'},
                {'range': [50, 75], 'color': 'orange'},
                {'range': [75, 100], 'color': 'red'}
            ],
        }
    ))
    fig.update_layout(height=250, margin={'t':40, 'b':40, 'l':40, 'r':40})
    return fig

# --- 4. SIDEBAR FOR USER INPUTS ---
st.sidebar.header("Enter Patient Information")
with st.sidebar.form("prediction_form"):
    age = st.number_input("Age", 1, 120, 30, 1)
    bmi = st.slider("BMI (Body Mass Index)", 10.0, 60.0, 25.0, 0.1)
    sex = st.selectbox("Sex", ["Male", "Female"])
    smoker = st.selectbox("Smoker?", ["No", "Yes"])
    glucose = st.slider("Glucose Level (mg/dL)", 50, 300, 90)
    cholesterol = st.slider("Cholesterol Level (mg/dL)", 100, 400, 200)
    alcohol = st.selectbox("Alcohol Consumption", ["Never", "Rarely", "Frequently"])
    activity = st.selectbox("Physical Activity", ["Low", "Moderate", "High"])
    diet = st.selectbox("Diet Quality", ["Poor", "Average", "Good"])
    bp = st.selectbox("Blood Pressure", ["Normal", "Low", "High"])
    history = st.selectbox("Family History of Disease?", ["No", "Yes"])
    
    submit_button = st.form_submit_button("Generate Health Dashboard")

# --- 5. MAIN PANEL LAYOUT WITH TABS ---
st.title("🩺 Health Risk Dashboard")
tab1, tab2 = st.tabs(["📊 Prediction Dashboard", "ℹ️ About the App"])

with tab1:
    if not submit_button:
        st.info("Please enter patient information in the sidebar and click 'Generate Health Dashboard'.")
    else:
        # --- PREDICTION LOGIC ---
        data = { "Age": age, "BMI": bmi, "GlucoseLevel": glucose, "CholesterolLevel": cholesterol, 
                 "Sex": sex, "Smoker": smoker, "AlcoholConsumption": alcohol, "PhysicalActivity": activity, 
                 "DietQuality": diet, "BloodPressure": bp, "FamilyHistory": history }
        input_df = pd.DataFrame([data])
        transformed_data = preprocessor.transform(input_df)
        
        # IMPORTANT: Use predict_proba()
        # It returns probabilities for [class_0, class_1] for each disease. We need class_1 (risk).
        # We assume the model is a multi-output classifier where each output has two classes (0 and 1).
        # The output format of predict_proba can vary. For scikit-learn's MultiOutputClassifier,
        # it's a list of arrays. We take the probability of the positive class (`[:, 1]`).
        try:
            probabilities = model.predict_proba(transformed_data)
            # This line handles the list of arrays from MultiOutputClassifier
            risk_probabilities = [prob[0][1] for prob in probabilities]
            result_probs = {disease: prob for disease, prob in zip(diseases, risk_probabilities)}
        except Exception as e:
            st.error(f"Could not generate probabilities. Ensure your model supports `predict_proba`. Error: {e}")
            st.stop()
        
        # --- DISPLAY DASHBOARD ---
        st.header("Risk Analysis")

        # Create columns for the gauges
        high_risk_diseases = {d: p for d, p in result_probs.items() if p > 0.5}
        
        if not high_risk_diseases:
            st.success("✅ Great news! No significant health risks were detected based on the provided data.")
        else:
            cols = st.columns(min(len(high_risk_diseases), 4))
            col_idx = 0
            for disease, prob in high_risk_diseases.items():
                with cols[col_idx]:
                    st.plotly_chart(create_gauge_chart(prob, disease), use_container_width=True)
                col_idx = (col_idx + 1) % len(cols)
        
        # --- DISPLAY RECOMMENDATIONS in an expander ---
        with st.expander("💡 View Health Recommendations", expanded=True):
            recommendations = [rec for disease, rec in recommendation_map.items() if disease in high_risk_diseases]
            if not recommendations:
                st.write("Keep up the healthy lifestyle!")
            else:
                for rec in recommendations:
                    st.info(rec)

with tab2:
    st.header("About This Application")
    st.write("""
    This interactive dashboard is designed to predict the risk of multiple common diseases based on user-provided health metrics.
    
    **How It Works:**
    1.  **Input Data**: You provide your information using the form in the sidebar.
    2.  **Preprocessing**: The data is cleaned and formatted to match the model's requirements.
    3.  **Prediction**: A trained machine learning model (Multi-Output Classifier) predicts the *probability* of having each disease.
    4.  **Visualization**: The results are displayed as interactive gauges, providing a clear and immediate understanding of potential health risks.
    
    **Disclaimer:**
    This tool is for informational purposes only and does not constitute medical advice. The predictions are based on statistical patterns and are not a substitute for consultation with a qualified healthcare professional.
    """)