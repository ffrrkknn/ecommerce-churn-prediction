# 📊 E-Commerce Customer Churn Prediction & Decision Support System

An end-to-end Machine Learning microservice and interactive decision-support dashboard designed to predict customer churn in e-commerce platforms and recommend actionable retention strategies.

## 🏗️ System Architecture

1. **Data Generation & Feature Engineering (`src/generate_data.py`, `src/train.py`):**
   - Simulates realistic e-commerce behavioral data (5,000 customer records with missing value injection).
   - Engineers domain-specific features (`OrdersPerMonth`, `CashbackPerOrder`, `HighRiskFlag`).
2. **ML Pipeline (`models/churn_pipeline.joblib`):**
   - End-to-end `Scikit-learn` Pipeline combining `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and `XGBoost Classifier` (`ROC-AUC: 0.754`).
3. **REST API Service (`src/api.py`):**
   - Built with **FastAPI** and **Pydantic** for strict request schema validation and real-time probability inference.
4. **Interactive Frontend (`app.py`):**
   - Built with **Streamlit** to allow business teams to simulate customer profiles and receive instant risk levels and retention recommendations.

## 🛠️ Tech Stack
- **Data & ML:** Python, Pandas, NumPy, Scikit-learn, XGBoost, Joblib
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Frontend:** Streamlit, Requests
- **Containerization:** Docker

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/ffrrkknn/ecommerce-churn-prediction.git](https://github.com/ffrrkknn/ecommerce-churn-prediction.git)
   cd ecommerce-churn-prediction