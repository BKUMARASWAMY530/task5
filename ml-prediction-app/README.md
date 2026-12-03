# Titanic Passenger Survival Prediction — Interactive ML Web App

An end-to-end, production-ready **Machine Learning Prediction Web Application** built with **Python, Streamlit, Pandas, Scikit-learn, and Joblib**. Users can adjust passenger attributes via interactive sliders, dropdowns, and radio buttons to receive live survival predictions and probability visualizations.

---

## 1. Problem Statement

Historical passenger outcomes aboard the RMS Titanic depended strongly on socio-economic cabin class, gender, age, and fare paid. Manually interpreting raw tabular passenger records does not provide an intuitive way to explore how individual factors shift survival odds.

## 2. Project Objectives

- Build a clean, reproducible Scikit-learn classification pipeline on the Titanic dataset (`Pclass`, `Sex`, `Age`, `Fare`).
- Prevent training-serving skew by preserving exact feature order (`["Pclass", "Sex", "Age", "Fare"]`) and imputation metadata inside `model.joblib`.
- Deliver a responsive, navy-and-white Streamlit dashboard with cached model loading (`@st.cache_resource`), input validation, metric cards, and Matplotlib probability plots.
- Prepare the repository for one-click deployment on **Streamlit Community Cloud**.

## 3. Technologies Used

| Layer | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (`RandomForestClassifier`) |
| Model Serialization | Joblib |
| Visualization | Matplotlib |
| Hosting | GitHub & Streamlit Community Cloud |

## 4. Project Structure

```text
ml-prediction-app/
│
├── app.py                # Streamlit interactive prediction dashboard
├── train_model.py        # End-to-end ML training & evaluation pipeline
├── model.joblib          # Serialized Random Forest model + feature schema
├── requirements.txt      # Pinned Python dependencies
├── README.md             # Project documentation
│
├── data/
│   └── titanic.csv       # 891-record Titanic passenger dataset
│
└── assets/
    └── dashboard.png     # Dashboard preview screenshot
```

## 5. Machine Learning Workflow

1. **Data Loading**: Reads `data/titanic.csv` and verifies required columns (`Survived`, `Pclass`, `Sex`, `Age`, `Fare`).
2. **Data Cleaning & Encoding**: Maps `Sex` (`female -> 0`, `male -> 1`) and coerces numeric types.
3. **Train / Test Split**: Performs an 80/20 stratified split (`random_state=42`).
4. **Leakage-Free Imputation**: Computes `Age` and `Fare` medians strictly from the training split and applies them to both training and test splits.
5. **Model Training**: Trains `RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=4, random_state=42)`.
6. **Evaluation**: Logs Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
7. **Serialization**: Saves the trained estimator, `feature_names`, `sex_mapping`, `imputation_medians`, and evaluation metrics to `model.joblib`.

## 6. Installation & Local Setup

```bash
# 1. Create folder structure (if setting up manually)
mkdir -p ml-prediction-app/data ml-prediction-app/assets
cd ml-prediction-app

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model and generate model.joblib
python train_model.py

# 5. Launch the Streamlit web app
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

## 7. Screenshots

![Titanic Survival ML Dashboard](assets/dashboard.png)

## 8. GitHub & Streamlit Community Cloud Deployment

### Step A — Push to GitHub

```bash
git init
git add .
git commit -m "feat: add Titanic survival ML prediction Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/ml-prediction-app.git
git push -u origin main
```

### Step B — Deploy on Streamlit Community Cloud

1. Visit [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**.
3. Select your repository (`<your-username>/ml-prediction-app`), branch (`main`), and main file path (`app.py`).
4. Click **Deploy!** — Streamlit Cloud installs `requirements.txt`, boots the app, and generates your public URL (`https://<your-app-name>.streamlit.app`).

### Step C — Mobile & Desktop Testing

- **Desktop**: Verify sidebar navigation, two-column form/results alignment, Matplotlib chart crispness, and `Dataset & Model Insights` tables.
- **Mobile**: Open the public `.streamlit.app` URL on a phone browser or Chrome DevTools device emulator (`390x844`) to verify stacked responsive columns, slider touch targets, and readable `st.metric` cards.
