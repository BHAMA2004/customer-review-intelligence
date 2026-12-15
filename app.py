
import streamlit as st
import pandas as pd
import joblib
import re
import os
from collections import Counter

import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Review Intelligence",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():

    sentiment_model = joblib.load(
        os.path.join(BASE_DIR, "models/sentiment_model.pkl")
    )

    category_patterns = joblib.load(
        os.path.join(BASE_DIR, "models/category_patterns.pkl")
    )

    return sentiment_model, category_patterns


sentiment_model, category_patterns = load_models()

# --------------------------------------------------
# FEEDBACK CATEGORIZATION
# --------------------------------------------------

def categorize_review(review):

    review = str(review).lower()

    categories = []

    for category, patterns in category_patterns.items():

        if any(pattern in review for pattern in patterns):
            categories.append(category)

    if not categories:
        categories.append("Other")

    return categories


# --------------------------------------------------
# SENTIMENT PREDICTION
# --------------------------------------------------

def predict_sentiment(review):

    prediction = sentiment_model.predict([review])[0]

    return prediction


# --------------------------------------------------
# APPLICATION TITLE
# --------------------------------------------------

st.title("📊 Customer Review Intelligence")

st.write(
    "An NLP-powered application for analyzing customer "
    "sentiment and identifying feedback categories."
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Sentiment Analysis",
        "Feedback Categories",
        "Single Review Prediction",
        "Bulk Review Analysis"
    ]
)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    st.write(
        "Analyze customer reviews using machine learning "
        "and rule-based feedback categorization."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Reviews Analyzed", "22,634")

    with col2:
        st.metric("Feedback Categories", "6")

    st.subheader("Sentiment Distribution")

    sentiment_data = pd.DataFrame({
        "Sentiment": ["Positive", "Neutral", "Negative"],
        "Count": [17442, 2823, 2369]
    })

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.barplot(
        data=sentiment_data,
        x="Sentiment",
        y="Count",
        ax=ax
    )

    ax.set_title("Customer Sentiment Distribution")

    st.pyplot(fig)

    st.subheader("Project Information")

    st.write("""
    - Dataset: Women's Clothing Reviews
    - Total cleaned reviews: 22,634
    - Sentiment classes: Positive, Neutral, Negative
    - Sentiment model: Logistic Regression
    - Text representation: TF-IDF
    - Feedback categorization: Keyword-based multi-label classification
    """)

# --------------------------------------------------
# SENTIMENT ANALYSIS
# --------------------------------------------------

elif page == "Sentiment Analysis":

    st.header("Sentiment Analysis")

    st.write("Explore the three sentiment classes.")

    sentiment_data = pd.DataFrame({
        "Sentiment": ["Positive", "Neutral", "Negative"],
        "Count": [17442, 2823, 2369]
    })

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.pie(
        sentiment_data["Count"],
        labels=sentiment_data["Sentiment"],
        autopct="%1.1f%%",
        startangle=90
    )

    ax.set_title("Sentiment Distribution")

    st.pyplot(fig)

    st.dataframe(sentiment_data, use_container_width=True)

# --------------------------------------------------
# FEEDBACK CATEGORIES
# --------------------------------------------------

elif page == "Feedback Categories":

    st.header("Feedback Category Analysis")

    category_data = pd.DataFrame({
        "Category": [
            "Product quality",
            "Other",
            "Pricing",
            "Returns and refunds",
            "Delivery and logistics",
            "Customer service"
        ],
        "Reviews": [
            17441,
            4643,
            1445,
            1438,
            127,
            28
        ]
    })

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=category_data,
        x="Reviews",
        y="Category",
        ax=ax
    )

    ax.set_title("Feedback Category Distribution")

    st.pyplot(fig)

    st.dataframe(category_data, use_container_width=True)

# --------------------------------------------------
# SINGLE REVIEW PREDICTION
# --------------------------------------------------

elif page == "Single Review Prediction":

    st.header("Analyze an Individual Review")

    review = st.text_area(
        "Enter a customer review:",
        placeholder="Example: The dress is beautiful but the fabric quality is poor."
    )

    if st.button("Analyze Review"):

        if review.strip():

            sentiment = predict_sentiment(review)

            categories = categorize_review(review)

            st.subheader("Prediction Results")

            st.write("Predicted Sentiment:")

            st.success(sentiment)

            st.write("Feedback Categories:")

            for category in categories:
                st.write(f"- {category}")

        else:
            st.warning("Please enter a review first.")

# --------------------------------------------------
# BULK REVIEW ANALYSIS
# --------------------------------------------------

elif page == "Bulk Review Analysis":

    st.header("Bulk Customer Review Analysis")

    st.write(
        "Upload a CSV file containing a column named review_text."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        if "review_text" not in df.columns:

            st.error(
                "The uploaded CSV must contain a review_text column."
            )

        else:

            if st.button("Analyze All Reviews"):

                with st.spinner("Analyzing customer reviews..."):

                    df = df.dropna(
                        subset=["review_text"]
                    ).copy()

                    df["sentiment"] = sentiment_model.predict(
                        df["review_text"].astype(str)
                    )

                    df["feedback_categories"] = df[
                        "review_text"
                    ].apply(categorize_review)

                st.success("Analysis completed!")

                st.subheader("Analysis Results")

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.subheader("Sentiment Distribution")

                st.bar_chart(
                    df["sentiment"].value_counts()
                )

                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Analysis Results",
                    data=csv,
                    file_name="customer_review_analysis.csv",
                    mime="text/csv"
                )
