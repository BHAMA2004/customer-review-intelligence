# Customer Review Intelligence

An NLP and Machine Learning web application that analyzes e-commerce customer reviews, predicts sentiment polarity (**Positive**, **Neutral**, **Negative**), and classifies feedback into actionable business categories.

**Live Application:** [Customer Review Intelligence on Streamlit Community Cloud](https://customer-review-intelligence-e5gwquyvrelktva5fudfsf.streamlit.app)  
**Track:** VIDHYA Internship Program 2026–2027 | Assignment 2 (Data Science & Applied AI)

---

## Overview

E-commerce platforms receive thousands of unstructured customer reviews every month. This system converts raw review text into structured business insights through:
* **Sentiment Classification:** Supervised classification using a serialized Scikit-learn `Pipeline` (`TfidfVectorizer` + `LogisticRegression`) trained on rating-derived sentiment labels.
* **Multi-Label Feedback Categorization:** Rule-based keyword pattern matching across six business domains (*Product Quality*, *Delivery and Logistics*, *Pricing*, *Customer Service*, *Returns and Refunds*, and *Other*).
* **Interactive Dashboard:** A five-page Streamlit web application supporting corpus analytics, single-review inference, and bulk CSV review processing with downloadable results.

---

## Dataset & Preprocessing

* **Dataset:** Women's Clothing E-Commerce Reviews (Kaggle / Hugging Face mirror: `chibifire/kaggle-womens-ecom-clothing-reviews`, `train` split).
* **Raw Records:** 23,486 reviews across 11 columns.
* **Data Cleaning & Deduplication:**
  1. Dropped 845 records with missing `review_text` (22,641 remaining).
  2. Removed 7 exact duplicate `review_text` entries, resulting in **22,634 unique cleaned reviews**.
* **Sentiment Label Mapping:**
  * Ratings **1–2** $\rightarrow$ `Negative` (2,369 reviews | 10.47%)
  * Rating **3** $\rightarrow$ `Neutral` (2,823 reviews | 12.47%)
  * Ratings **4–5** $\rightarrow$ `Positive` (17,442 reviews | 77.06%)
* **Text Preprocessing:** Lowercasing, alphabetic word-boundary tokenization, and NLTK English stop-word filtering while preserving negation words (`no`, `nor`, `not`, `never`, `neither`, `none`, `nobody`, `nothing`).

---

## Model Evaluation Summary

Evaluated on a stratified 80/20 train-test split (`random_state=42`, 18,107 training / 4,527 test records):

| Metric | Multinomial Naive Bayes | Logistic Regression (Selected) |
| :--- | :---: | :---: |
| **Accuracy** | 75.57% | **79.19%** |
| **Macro Precision** | 57.96% | **59.37%** |
| **Macro Recall** | **65.57%** | 63.36% |
| **Macro F1-Score** | 60.12% | **60.98%** |
| **Weighted F1-Score** | 78.39% | **80.52%** |

---

## Repository Structure

```text
customer-review-intelligence/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   ├── category_patterns.pkl
│   ├── naive_bayes_model.pkl
│   └── sentiment_model.pkl
└── data/
    ├── sample_reviews.csv
    └── customer_review_analysis.csv
