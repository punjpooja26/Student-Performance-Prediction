import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd


# ===============================
# Load Dataset (shared)
# ===============================
@st.cache_data
def load_data():
    return pd.read_csv("StudentsPerformance.csv")


# ===============================
# 1. Gender-wise Average Score
# ===============================
def gender_average_chart(df):
    df["average"] = (
        df["math score"] +
        df["reading score"] +
        df["writing score"]
    ) / 3

    fig, ax = plt.subplots(figsize=(6,4))
    df.groupby("gender")["average"].mean().plot(kind="bar", ax=ax)
    ax.set_title("Average Score by Gender")
    ax.set_ylabel("Average Score")

    st.pyplot(fig)


# ===============================
# 2. Reading vs Math
# ===============================
def reading_vs_math(df):
    fig, ax = plt.subplots(figsize=(6,4))
    ax.scatter(df["reading score"], df["math score"])
    ax.set_xlabel("Reading Score")
    ax.set_ylabel("Math Score")
    ax.set_title("Reading vs Math Score")

    st.pyplot(fig)


# ===============================
# 3. Writing vs Math
# ===============================
def writing_vs_math(df):
    fig, ax = plt.subplots(figsize=(6,4))
    ax.scatter(df["writing score"], df["math score"])
    ax.set_xlabel("Writing Score")
    ax.set_ylabel("Math Score")
    ax.set_title("Writing vs Math Score")

    st.pyplot(fig)


# ===============================
# 4. Lunch Type Impact
# ===============================
def lunch_impact(df):
    fig, ax = plt.subplots(figsize=(6,4))
    df.groupby("lunch")["math score"].mean().plot(kind="bar", ax=ax)
    ax.set_title("Lunch Type vs Math Score")
    ax.set_ylabel("Average Math Score")

    st.pyplot(fig)


# ===============================
# 5. Test Prep Impact
# ===============================
def test_prep_impact(df):
    fig, ax = plt.subplots(figsize=(6,4))
    df.groupby("test preparation course")["math score"].mean().plot(kind="bar", ax=ax)
    ax.set_title("Test Preparation Course Impact")
    ax.set_ylabel("Average Math Score")

    st.pyplot(fig)
