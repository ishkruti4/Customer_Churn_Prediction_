import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report

# Set random seed for reproducibility
np.random.seed(42)

def load_or_generate_data():
    csv_filename = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    if os.path.exists(csv_filename):
        try:
            df = pd.read_csv(csv_filename)
            if df.empty:
                raise ValueError("CSV file is empty")
            print(f"--- Found real dataset: '{csv_filename}'. Loading... ---")
        except (pd.errors.EmptyDataError, ValueError):
            print(f"--- Real dataset '{csv_filename}' is empty or invalid. Generating realistic synthetic data... ---")
            df = generate_synthetic_data()
    else:
        print(f"--- Real dataset '{csv_filename}' not found. Generating realistic synthetic data... ---")
        df = generate_synthetic_data()
    return df

def generate_synthetic_data():
    # Generate 1000 records of highly representative dummy data 
    n_samples = 1000
    df = pd.DataFrame({
        'customerID': [f"CUST_{i}" for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': np.random.randint(1, 72, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.3, 0.45, 0.25]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.2, 0.25]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples, p=[0.35, 0.25, 0.2, 0.2]),
        'MonthlyCharges': np.random.uniform(18.25, 118.75, n_samples),
        'TotalCharges': np.random.uniform(18.25, 8000.0, n_samples),
        'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.265, 0.735])
    })
    return df

# 1. Load data 
df = load_or_generate_data()

# 2. Data Cleaning & Preprocessing 
print("Cleaning data...")
df = df.replace(" ", np.nan)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Drop irrelevant primary identifier columns
X = df.drop(columns=['customerID', 'Churn'])
y = df['Churn'].apply(lambda x: 1 if x == 'Yes' else 0)

# Define column types for transform pipelines
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
cat_cols = [c for c in X.columns if c not in num_cols]

# Build Preprocessing Pipelines
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), cat_cols)
    ])

# 3. Split dataset into train and test sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Fetch names of categorical features after encoding
encoded_cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols)
feature_names = num_cols + list(encoded_cat_names)

print(f"Dataset processed. Features count: {len(feature_names)}")

# 4. Initialize Models 
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss')
}

# 5. Train and Evaluate Models 
results = {}
for name, model in models.items():
    print(f"\n--- Training {name} ---")
    model.fit(X_train_processed, y_train)
    predictions = model.predict(X_test_processed)
    probabilities = model.predict_proba(X_test_processed)[:, 1]
    
    results[name] = {
        'Accuracy': accuracy_score(y_test, predictions),
        'Precision': precision_score(y_test, predictions),
        'Recall (Sensitivity)': recall_score(y_test, predictions),
        'ROC-AUC Score': roc_auc_score(y_test, probabilities)
    }
    
    print(classification_report(y_test, predictions))

# Display Comparative Metrics
results_df = pd.DataFrame(results).T
print("\n=== Model Evaluation Summary ===")
print(results_df.to_string())

# 6. Plot Feature Importance for Random Forest 
rf_model = models['Random Forest']
importances = rf_model.feature_importances_
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
importance_df = importance_df.sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df, x='Importance', y='Feature', palette='viridis')
plt.title('Top 10 Crucial Features (Random Forest)')
plt.tight_layout()
plt.savefig('churn_feature_importance.png')
print("\nFeature importance plot exported to 'churn_feature_importance.png'")
plt.close()
