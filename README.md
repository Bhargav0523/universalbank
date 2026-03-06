# 🏦 Universal Bank — Personal Loan Intelligence Dashboard

A full-featured **Streamlit** analytics dashboard analyzing which customers are most likely to accept a **Personal Loan** offer.

## 🔗 Live Demo
Deploy to [Streamlit Cloud](https://streamlit.io/cloud) in one click.

---

## 📊 Features

### Four Analytics Types
| Type | What it covers |
|------|---------------|
| **Descriptive** | Customer demographics, income & age distributions, loan acceptance rate, family & education breakdowns |
| **Diagnostic** | Differentiators between acceptors vs rejectors, correlation heatmap, banking service adoption, income group deep-dives |
| **Predictive** | Logistic Regression, Random Forest & Gradient Boosting models with ROC curves, feature importances, and a live predictor widget |
| **Prescriptive** | Targeting priority segments, 6 strategic recommendations, ROI simulation by targeting strategy |

### Interactive Features
- 🎛️ **Sidebar filters** — Income range, Education level, Family size, Age group
- 🍩 **Drill-down donut chart** — Explore acceptance by Education / Income Group / Family / Age
- 🔮 **Live predictor** — Enter any customer profile and get instant acceptance probability
- 📈 **ROI projection chart** — Compare targeting strategies side-by-side

---

## 🚀 Deploy to Streamlit Cloud

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: Universal Bank Dashboard"
git remote add origin https://github.com/YOUR_USERNAME/universal-bank-dashboard.git
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Click **"New app"**
3. Select your GitHub repo and branch
4. Set **Main file path** to `app.py`
5. Click **Deploy!**

---

## 📁 File Structure

```
universal-bank-dashboard/
├── app.py                  # Main Streamlit dashboard
├── UniversalBank.csv       # Dataset (5,000 customers)
├── requirements.txt        # Python dependencies
└── README.md
```

> ⚠️ **Important:** Place `UniversalBank.csv` in the same directory as `app.py` before running.

---

## 🏃 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 🗂️ Dataset Description

| Column | Description |
|--------|-------------|
| Age | Customer age (years) |
| Experience | Years of professional experience |
| Income | Annual income (K$) |
| Family | Family size (1–4) |
| CCAvg | Avg monthly credit card spending (K$) |
| Education | 1=Undergrad, 2=Graduate, 3=Advanced/Professional |
| Mortgage | Value of house mortgage (K$) |
| Personal Loan | **Target** — 1=Accepted, 0=Rejected |
| Securities Account | Has a securities account? (0/1) |
| CD Account | Has a certificate of deposit account? (0/1) |
| Online | Uses online banking? (0/1) |
| CreditCard | Has a credit card with the bank? (0/1) |

---

## 📦 Tech Stack
- **Streamlit** — Dashboard framework
- **Plotly** — Interactive visualizations
- **scikit-learn** — ML models (Logistic Regression, Random Forest, Gradient Boosting)
- **Pandas / NumPy** — Data manipulation
