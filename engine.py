# ----------------------------
# Step 1: Load and Prepare Financial Data
# ----------------------------
import pandas as pd
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import shap

file_path = "extracted_financials.xlsx"

# Read the single sheet
df = pd.read_excel(file_path)
df.columns = df.columns.str.strip()  # Remove any whitespace in column names

# Convert numeric columns
numeric_cols = ["Net Income", "Total Revenue", "Total Assets", "Stockholders Equity", "Current Debt"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Rename columns for convenience
df.rename(columns={
    "Net Income": "NetIncome",
    "Total Revenue": "TotalRevenue",
    "Stockholders Equity": "Equity",
    "Current Debt": "TotalDebt",
    "Total Assets": "TotalAssets"
}, inplace=True)

# Drop rows with missing essential data
df.dropna(subset=["NetIncome", "TotalRevenue", "TotalAssets", "Equity", "TotalDebt"], inplace=True)

# ----------------------------
# Step 2: Compute Derived Features
# ----------------------------
df['ROE'] = df['NetIncome'] / df['Equity'].replace(0, 1)
df['DebtRatio'] = df['TotalDebt'] / df['TotalAssets'].replace(0, 1)
df['ProfitMargin'] = df['NetIncome'] / df['TotalRevenue'].replace(0, 1)

# ----------------------------
# Step 3: Rule-based Credit Score
# ----------------------------
def compute_credit_score(row):
    score = 500
    score += row['ROE'] * 100
    score -= row['DebtRatio'] * 200
    score += row['ProfitMargin'] * 150
    score += row.get('impact_score', 0) * 50  # if news data exists
    return max(0, min(1000, score))

df['CreditScore'] = df.apply(compute_credit_score, axis=1)

# Risk bands
def risk_band(score):
    if score >= 750:
        return "Low Risk"
    elif score >= 650:
        return "Medium Risk"
    else:
        return "High Risk"

df['RiskCategory'] = df['CreditScore'].apply(risk_band)

# ----------------------------
# Step 4: Train Adaptive Model
# ----------------------------
features = ['ROE', 'DebtRatio', 'ProfitMargin', 'NetIncome', 'Equity', 'TotalDebt', 'TotalRevenue']

X = df[features].fillna(0)
y = df['CreditScore']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = SGDRegressor(max_iter=5000, tol=1e-3)
model.fit(X_scaled, y)

joblib.dump(model, "adaptive_credit_model.pkl")
joblib.dump(scaler, "scaler.pkl")

# ----------------------------
# Save all company financials + calculated metrics
# ----------------------------
output_columns = [
    "Company",
    "NetIncome",
    "TotalRevenue",
    "TotalAssets",
    "TotalDebt",
    "Equity",
    "ROE",
    "DebtRatio",
    "ProfitMargin",
    "CreditScore",
    "RiskCategory"
]

output_df = df[output_columns]
output_file = "company_financials_with_scores.xlsx"
output_df.to_excel(output_file, index=False)

print(f"✅ File saved: {output_file}")

# ----------------------------
# Step 5: SHAP Explainability
# ----------------------------
explainer = shap.Explainer(model.predict, X_scaled)
shap_values = explainer(X_scaled)

shap.summary_plot(shap_values, features=features)

print("✅ Adaptive Scoring Engine complete: Credit scores computed, risk categorized, model trained.")
