# Smart Food Habit Analyzer & Health Risk Predictor

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans

# =========================
# Load Trained Model
# =========================
model = pickle.load(open("model.pkl", "rb"))

# =========================
# Page Configuration
# =========================
st.set_page_config(page_title="AI FoodSense", layout="wide")

# =========================
# Title
# =========================
st.title("🍎 AI FoodSense | Smart Food Habit Analyzer & Health Risk Predictor")

# =========================
# Sidebar Navigation
# =========================
menu = st.sidebar.selectbox(
    "Navigation Menu",
    [
        "🏠 Home",
        "🔍 Predict Risk",
        "📊 Visualization",
        "🤖 Clustering",
        "🩺 Health Insights",
        "ℹ️ About Project"
    ]
)

# =========================
# HOME PAGE
# =========================
if menu == "🏠 Home":
    st.header("Welcome to AI FoodSense")
    st.write("""
    AI FoodSense helps analyze food habits and predicts health risk based on:
    - Junk Food Frequency
    - Fruit Intake
    - Water Intake
    - Physical Activity
    - Sugary Drinks
    - BMI Category

    This project uses Machine Learning for:
    ✔ Health Risk Prediction  
    ✔ Data Visualization  
    ✔ User Clustering  
    ✔ Health Insights  
    """)


# PREDICT RISK PAGE
elif menu == "🔍 Predict Risk":

    st.header("Predict Your Health Risk")

    junk = st.slider("Junk Food Frequency (0=Never, 4=Daily)", 0, 4)
    fruit = st.slider("Fruit Intake (0=Low, 2=High)", 0, 2)
    water = st.slider("Water Intake (0=Low, 2=High)", 0, 2)
    activity = st.slider("Physical Activity (0=Low, 2=High)", 0, 2)
    sugary = st.slider("Sugary Drinks (0=Low, 2=High)", 0, 2)
    bmi = st.slider("BMI Category (0=Normal, 3=Obese)", 0, 3)

    if st.button("Predict Health Risk"):

        # Calculate risk_score exactly like Colab
        risk_score = (
            junk * 2 +
            sugary * 2 +
            bmi * 3 -
            fruit * 2 -
            water * 1 -
            activity * 2
        )

        # Full 7-feature input
        user_data = np.array([[junk, fruit, water, activity, sugary, bmi, risk_score]])

        # Prediction
        prediction = model.predict(user_data)

        # Show risk score
        st.info(f"Calculated Risk Score: {risk_score}")

        # Output
        if prediction[0] == 0:
            st.success("Low Risk ✅")
        elif prediction[0] == 1:
            st.warning("Medium Risk ⚠️")
        else:
            st.error("High Risk ❌")


# VISUALIZATION PAGE

elif menu == "📊 Visualization":

    st.header("Data Visualization Dashboard")

    # Load Dataset
    df = pd.read_csv("dataset.csv")

    # Risk Level Distribution
    st.subheader("1. Risk Level Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x="risk_level", data=df, ax=ax)
    ax.set_xlabel("Risk Level")
    ax.set_ylabel("Count of People")
    ax.set_title("Distribution of Health Risk Levels")
    st.pyplot(fig)

    # Correlation Heatmap
    st.subheader("2. Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    st.pyplot(fig)

    # Scatter Plot
    st.subheader("3. Junk Food vs BMI Category")
    fig, ax = plt.subplots()
    sns.scatterplot(
        x="Junk_Food_Frequency",
        y="BMI_Category",
        hue="risk_level",
        data=df,
        ax=ax
    )
    ax.set_xlabel("Junk Food Frequency")
    ax.set_ylabel("BMI Category")
    ax.set_title("Junk Food Frequency vs BMI")
    st.pyplot(fig)


# CLUSTERING PAGE
elif menu == "🤖 Clustering":

    st.header("User Health Habit Clustering")

    df = pd.read_csv("dataset.csv")

    X = df[["Junk_Food_Frequency", "BMI_Category"]]

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X)

    fig, ax = plt.subplots()

    scatter = ax.scatter(
        df["Junk_Food_Frequency"],
        df["BMI_Category"],
        c=df["Cluster"]
    )

    ax.set_xlabel("Junk Food Frequency")
    ax.set_ylabel("BMI Category")
    ax.set_title("User Segmentation Based on Health Habits")

    st.pyplot(fig)

# HEALTH INSIGHTS PAGE
elif menu == "🩺 Health Insights":

    st.header("Health Insights & Recommendations")

    st.write("✔ Frequent junk food intake increases health risk.")
    st.write("✔ Higher sugary drink consumption may increase BMI.")
    st.write("✔ More fruit intake supports better nutrition.")
    st.write("✔ Proper water intake improves metabolism.")
    st.write("✔ Physical activity lowers obesity risk.")
    st.write("✔ Balanced lifestyle reduces long-term health problems.")

# ABOUT PROJECT PAGE

elif menu == "ℹ️ About Project":

    st.header("About AI FoodSense")

    st.write("""
    Project Name: AI FoodSense  
    Type: Major Project (B.Tech Final Year)  

    Objective:
    To analyze food habits and predict health risks using Machine Learning.

    Technologies Used:
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Matplotlib
    - Seaborn
    - Scikit-learn

    Features:
    ✔ Health Risk Prediction  
    ✔ Data Visualization Dashboard  
    ✔ Clustering Analysis  
    ✔ Personalized Health Insights  

    Developed for academic major project submission.
    """)