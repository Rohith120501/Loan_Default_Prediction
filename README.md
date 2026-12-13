# 💰 Loan Default Prediction with EDA & Visualization

A machine learning project that analyzes borrower financial data and predicts whether a borrower will **repay** ✅ or **default** ❌ on a loan.

---

## 📌 Project Objective

Analyze borrower information, explore the factors linked to loan default, and build classification models to predict the target variable:

| Loan_Default | Meaning |
|:---:|---|
| `0` | ✅ Non-Default (repaid) |
| `1` | ❌ Default |

---

## 📂 Dataset

- **File:** `loan_default_dataset.csv`
- **Size:** 10,000 borrowers × 16 columns (9,851 rows after cleaning)
- **Class balance:** ~78% non-default / ~22% default ⚖️
- **Note:** the dataset is synthetic, so results may not directly reflect real-world lending outcomes.

| Feature | Description |
|---|---|
| `Applicant_ID` | Unique applicant identifier (dropped before modeling) |
| `Age` | Applicant age |
| `Employment_Type` | Salaried / Self-employed / Contract |
| `Employment_Years` | Years of employment |
| `Monthly_Income` | Monthly income |
| `Credit_Score` | Credit score (300–850) |
| `Loan_Amount` | Requested loan amount |
| `Loan_Term_Months` | Loan duration in months |
| `Interest_Rate` | Loan interest rate (%) |
| `Existing_Loans` | Number of existing loans |
| `Existing_Monthly_Debt` | Current monthly debt payments |
| `Previous_Missed_Payments` | Count of earlier missed payments |
| `Loan_Purpose` | Personal, Home, Vehicle, Medical, Business, Education |
| `Loan_EMI` | Monthly instalment for the loan |
| `Debt_to_Income_Ratio` | (Existing debt + EMI) / Income × 100 |
| `Loan_Default` | 🎯 Target variable |

---

## 🛠️ Tech Stack

- 🐍 **Python**
- 🐼 **pandas**, **NumPy** – data handling
- 📊 **Matplotlib**, **Seaborn** – visualization
- 🤖 **scikit-learn** – modeling and evaluation
- 📓 **Jupyter Notebook**

---

## 🔄 Workflow

1. **🔍 Data Inspection** – shape, dtypes, duplicates, missing values
2. **🧹 Data Cleaning**
   - Dropped rows with missing `Employment_Years` / `Loan_Purpose` (<1% of data)
   - Imputed `Monthly_Income` (median) and `Credit_Score` (mean)
3. **📈 Outlier Analysis** – IQR method; valid financial outliers were **kept** since they carry default-risk signal
4. **🧮 DTI Consistency Fix** – recalculated `Debt_to_Income_Ratio` after imputation (max difference reduced from ~361.8 to 0.005)
5. **📊 Exploratory Data Analysis**
   - Target distribution (count + pie chart)
   - Histograms of numeric features, counts of loan purpose and employment type
   - Bivariate box plots and default-rate bar plots
   - Correlation heatmap
6. **✂️ Train/Test Split** – 80/20, stratified, done **before** imputation to prevent data leakage 🔒
7. **⚙️ Preprocessing** – train-only imputation values, one-hot encoding, `StandardScaler` (for Logistic Regression)
8. **🤖 Modeling** – Logistic Regression and Random Forest
9. **🎛️ Fine-tuning** – tried `class_weight='balanced'` on both models
10. **📉 Evaluation** – accuracy, precision, recall, F1, ROC-AUC
11. **⭐ Feature Importance** – from Random Forest
12. **🧑 New Customer Prediction** – scoring a single new applicant

---

## 📊 Results

### Baseline models

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| 🏆 Logistic Regression | **83.92%** | 71.94% | 42.52% | 53.45% | **84.46%** |
| 🌲 Random Forest | 83.51% | 70.36% | 41.59% | 52.28% | 83.13% |

### With class balancing

| Model | Accuracy | Precision | Recall | F1-Score |
|---|:---:|:---:|:---:|:---:|
| Logistic Regression (balanced) | 76.86% | 47.92% | 75.47% | 58.62% |
| Random Forest (balanced) | 83.51% | 73.95% | 37.15% | 49.46% |

> 💡 Balancing raised Logistic Regression recall substantially (42.5% → 75.5%) but cost accuracy and precision. Random Forest didn't improve, so the original models were retained as the baseline.

### 🔑 Top Features (Random Forest)

1. Debt_to_Income_Ratio (0.154)
2. Credit_Score (0.148)
3. Loan_EMI (0.093)
4. Interest_Rate (0.089)
5. Monthly_Income (0.074)

---

## 🧑‍💼 Example Prediction

A salaried 32-year-old with ₹55,000 monthly income, a credit score of 750, and a ₹3,00,000 personal loan over 36 months at 10.5%:

- EMI ≈ 9,750.73 and DTI ≈ 26.82%
- **Default probability: 2.63%** → ✅ **Safe**

---

## ✅ Key Takeaways

- Debt-to-Income Ratio and Credit Score are the strongest default indicators.
- Logistic Regression slightly outperformed Random Forest.
- ⚠️ **Limitation:** recall is low at the default 0.5 threshold, so many actual defaulters are missed.

## 🚀 Future Improvements

- Tune the decision threshold to improve recall
- Try SMOTE or other resampling methods
- Test gradient boosting (XGBoost, LightGBM)
- Hyperparameter tuning with cross-validation
- Add precision-recall curves and confusion matrices
- Validate on real-world lending data

---

## ▶️ How to Run

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn jupyter

# 3. Place loan_default_dataset.csv in the project folder
#    and update the file path in the notebook's read_csv cell

# 4. Launch the notebook
jupyter notebook LoanDefaultPrediction.ipynb
```

---

## 👤 Author

**Sri Ganesh Rohith Varma Watada**

⭐ If you found this project useful, consider giving it a star!
