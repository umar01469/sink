import streamlit as st
import pandas as pd
import pickle
import os

# ------------------------------
# Load model + scaler
# ------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "model.pkl")

with open(model_path, "rb") as f:
    data = pickle.load(f)
    model = data["model"]
    scaler = data["scaler"]

# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(
    page_title="Titanic Survival Predictor 🚢",
    page_icon="🧊",
    layout="wide",
)

# ------------------------------
# Custom CSS Styling
# ------------------------------
st.markdown(
    """
    <style>
    body {
        background: linear-gradient(135deg, #1f4037, #99f2c8);
        color: white;
    }
    .stSidebar {
        background-color: #2c3e50 !important;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        font-size: 20px;
        margin: 10px;
        background: #ecf0f1;
        color: #2c3e50;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.2);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------
# App Title
# ------------------------------
st.title("🚢 Titanic Survival Prediction")
st.markdown("### Will you survive the Titanic disaster? Enter your details below!")

# ------------------------------
# Sidebar Inputs
# ------------------------------
st.sidebar.header("🧾 Passenger Features")

def user_input_features():
    Pclass = st.sidebar.radio("Passenger Class (Pclass)", [1, 2, 3])
    Sex = st.sidebar.selectbox("Sex", ["female", "male"])
    Age = st.sidebar.slider("Age", 0, 80, 25)
    SibSp = st.sidebar.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
    Parch = st.sidebar.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)
    Fare = st.sidebar.slider("Fare", 0, 500, 30)
    Embarked = st.sidebar.selectbox("Port of Embarkation", ["C", "Q", "S"])

    # Encoding same as training
    sex_map = {"female": 0, "male": 1}
    embarked_map = {"C": 0, "Q": 1, "S": 2}

    data = {
        "Pclass": Pclass,
        "Sex": sex_map[Sex],
        "Age": Age,
        "SibSp": SibSp,
        "Parch": Parch,
        "Fare": Fare,
        "Embarked": embarked_map[Embarked]
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# ------------------------------
# Display Passenger Input
# ------------------------------
st.subheader("🔹 Passenger Input Features")
st.table(input_df)

# ------------------------------
# Prediction
# ------------------------------
input_scaled = scaler.transform(input_df)
prediction = model.predict(input_scaled)[0]
prediction_proba = model.predict_proba(input_scaled)[0]

# ------------------------------
# Results Display
# ------------------------------
st.subheader("🔮 Prediction Result")

if prediction == 1:
    st.markdown(
        f"<div class='prediction-box'> ✅ Passenger **SURVIVED**<br> Probability: {prediction_proba[1]:.2f} </div>",
        unsafe_allow_html=True
    )
else:
    st.markdown(
        f"<div class='prediction-box'> ❌ Passenger **DID NOT SURVIVE**<br> Probability of Survival: {prediction_proba[1]:.2f} </div>",
        unsafe_allow_html=True
    )

# Progress Bar for Survival Probability
st.subheader("📊 Survival Probability")
st.progress(float(prediction_proba[1]))

# Show Both Probabilities in Columns
col1, col2 = st.columns(2)
col1.metric("🪦 Did Not Survive (0)", f"{prediction_proba[0]*100:.1f}%")
col2.metric("💚 Survived (1)", f"{prediction_proba[1]*100:.1f}%")
