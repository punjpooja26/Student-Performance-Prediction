import streamlit as st
import warnings
warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
import charts

import pandas as pd
import pickle
import os
import sklearn
print(sklearn.__version__)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "artifacts", "model.pkl")
preprocessor_path = os.path.join(BASE_DIR, "artifacts", "preprocessor.pkl")

model = pickle.load(open(model_path, "rb"))
preprocessor = pickle.load(open(preprocessor_path, "rb"))





# 🎓 Student Performance Prediction System
st.sidebar.title("📌 Navigation Menu")
menu = st.sidebar.radio(
    "Go to:",
    ["🏠 Home", "📘 About Project", "📂 Dataset Overview", "🤖 Model", "🧮 Prediction", "📊 Insights", "🚀 Tech Stack"]
)

if menu == "🏠 Home":
    st.title("🎓 Student Performance Prediction System")
    


    st.markdown("""
    Welcome to the **AI-Powered Student Performance Dashboard**.
    
    This application uses **Machine Learning** to analyze student academic data
    and predict **Math Scores** based on multiple academic and socio-economic factors.
    """)
   # Create two columns: one for text, one for image
    col1, col2 = st.columns([2,1])  # wider text column, smaller image column

    with col1:
        st.markdown("""
        Welcome to the **AI-Powered Student Performance Dashboard**!  
        This application helps predict **Math Scores** based on academic and socio-economic factors.  
        """)

        st.markdown("✨ Explore, Predict, and Gain Insights into Student Outcomes!")

    with col2:
        st.image("student.jpg", width=200)  # smaller image size
     # Feature Highlights
    st.header("✨ What You Can Do Here")
    st.markdown("""
    - 🔍 Explore student performance data  
    - 🤖 Predict exam scores using ML models  
    - 📊 Gain insights into academic outcomes  
    - 🚀 Experience an end-to-end ML deployment pipeline  
    """)

    # Fun callout box
    st.info("💡 Tip: Head over to the **Prediction Tab** to try out the model yourself!")





elif menu == "📘 About Project":
    st.header("📘 About the Project")
    st.markdown("""
    This project is built as an **end-to-end Machine Learning application**
    covering the complete lifecycle:
    
    ✔ Data Analysis & Visualization  
    ✔ Feature Engineering & Preprocessing  
    ✔ Model Training & Evaluation  
    ✔ Model Serialization (Pickle)  
    ✔ Web Deployment using Streamlit  
    """)

elif menu == "📂 Dataset Overview":
    st.header("📂 Dataset Overview")
    st.markdown("""
    The dataset contains student academic and demographic information such as:
    - Gender  
    - Race / Ethnicity  
    - Parental Level of Education  
    - Lunch Type  
    - Test Preparation Course  
    - Reading Score  
    - Writing Score  
    
    📌 **Target Variable:** Math Score
    """)
elif menu == "🤖 Model":
    st.header("🤖 Machine Learning Model")
    st.markdown("""
    The prediction model is trained using supervised regression techniques.
    
    🔧 **Technologies Used:**  
    - Python  
    - Pandas, NumPy  
    - Scikit-Learn  
    - CatBoost / XGBoost  
    - Pickle (Model Serialization)  
    """)

elif menu == "🧮 Prediction":
    st.header("🧮 Prediction")
    # 🎯 Student Exam Performance Predictor
    st.header("🎯 Predict Your Math Score")
    st.markdown("""
Welcome to the **AI-Powered Student Exam Performance Predictor**!  
Fill in the details below and click the button to see your predicted **Math Score** 📈.
""")
    # 📋 Input Form
    with st.form("prediction_form"):
        st.subheader("📝 Enter Student Details")
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("👤 Gender", ["male", "female"])
            race_ethnicity = st.selectbox("🌍 Race/Ethnicity", ["group A", "group B", "group C", "group D", "group E"])
            parental_education = st.selectbox("🎓 Parental Level of Education", [
                "some high school", "high school", "some college", "associate's degree", "bachelor's degree", "master's degree"
            ])
        with col2:
            lunch = st.selectbox("🍱 Lunch Type", ["standard", "free/reduced"])
            test_prep = st.selectbox("📚 Test Preparation Course", ["none", "completed"])
            reading_score = st.slider("📖 Reading Score (out of 100)", 0, 100, 70)
            writing_score = st.slider("✍️ Writing Score (out of 100)", 0, 100, 70)

        submitted = st.form_submit_button("🚀 PREDICT YOUR MATHS SCORE")
    
    # 🔍 Prediction Logic
    if submitted:
        input_data = pd.DataFrame({
            "gender": [gender],
            "race/ethnicity": [race_ethnicity],
            "parental level of education": [parental_education],
            "lunch": [lunch],
            "test preparation course": [test_prep],
            "reading score": [reading_score],
            "writing score": [writing_score]
        })
        st.markdown("### 📊 Input Summary")
        st.dataframe(input_data)

        processed = preprocessor.transform(input_data)
        prediction = model.predict(processed)
        st.success(f"🎉 Predicted Math Score: **{prediction[0]:.2f}** / 100")



elif menu == "📊 Insights":
    st.header("📊 Student Performance Dashboard")

    df = charts.load_data()

    st.markdown("""
    This dashboard presents insights derived from exploratory
    data analysis used during model development.
    """)

    st.subheader("👥 Gender-wise Performance")
    charts.gender_average_chart(df)

    st.subheader("📖 Reading vs Math Relationship")
    charts.reading_vs_math(df)

    st.subheader("✍️ Writing vs Math Relationship")
    charts.writing_vs_math(df)

    st.subheader("🍱 Lunch Type Impact")
    charts.lunch_impact(df)

    st.subheader("📚 Test Preparation Impact")
    charts.test_prep_impact(df)



elif menu == "🚀 Tech Stack":
    st.header("🚀 Tech Stack")
    st.markdown("""
    - **Programming:** Python  
    - **Data Analysis:** Pandas, NumPy  
    - **Machine Learning:** Scikit-Learn, CatBoost, XGBoost  
    - **Web App:** Streamlit  
    - **Model Storage:** Pickle  
    - **Version Control:** Git & GitHub  
    - **Deployment Ready:** Docker / Cloud Compatible  
    """)
    st.markdown("---")
    st.markdown("**Built with ❤️ by Pooja Punj**| *Aspiring Data Scientist*")