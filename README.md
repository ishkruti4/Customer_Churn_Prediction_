# Telecom Customer Churn Prediction

This project focuses on identifying which customers are most likely to cancel their subscriptions to a telecommunications service. By analyzing historical usage patterns, contract details, and payment histories, we can predict customer churn and implement targeted marketing strategies to retain them.  

## Project Overview

In subscription-based industries like telecom, keeping a current customer is much cheaper than winning a new one. This project walks through the process of building, training, and comparing three machine learning models (Logistic Regression, Random Forest, and XGBoost) to predict customer churn.  

### Key Insights from Exploratory Data Analysis (EDA)

- **The Contract Cushion:** Month-to-month contract holders are significantly more likely to cancel their subscriptions. Long-term contracts serve as administrative stabilizers.
- **Auto-Pay Advantage:** Customers using manual billing methods (like electronic checks) have much higher churn rates compared to those on automatic payment methods.
- **The Fiber Optic Paradox:** Even though fiber optic internet is a premium, high-speed option, customers on these plans show a surprisingly high rate of churn. This suggests that premium prices raise customer expectations, making them less tolerant of service issues.
- **Retention Anchors:** Subscriptions to auxiliary services—such as online security, data backup, and technical support—drastically decrease customer churn by raising the perceived effort of switching to another provider.

## Machine Learning Models: A Layman's Analogy

### 1. Logistic Regression (The Weight Balance Scale)

Imagine a traditional balance scale. On one side, we place weights for things that encourage customers to churn (like month-to-month contracts). On the other side, we place weights for things that keep them loyal (like long tenure or automatic billing). The model sums up these weights and uses a smooth S-curve called the **Sigmoid function** to convert the total into a clean probability between $0$ and $1$.  

Mathematically, it calculates:

$$P(Y=1 \mid X) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 X_1 + \dots + \beta_n X_n)}}$$

### 2. Random Forest (The Diagnostic Board of Experts)

Instead of relying on one decision-making flowchart, Random Forest builds an entire panel of independent flowcharts (decision trees). Each tree is trained on a random slice of the customer database and a random selection of characteristics. When a customer profile is evaluated, every tree casts its vote. The majority vote determines the final prediction, reducing the risk of a single tree making a biased mistake.  

### 3. XGBoost (The Team of Sequential Mentors)

Unlike Random Forest where everyone works in parallel, XGBoost builds trees one after another. The first tree makes a rapid guess but makes several mistakes. The second tree is then built specifically to study and correct those exact mistakes. The third tree builds on those corrections, and so on. This sequential process builds a highly accurate predictive model.  

## Evaluation Metrics Explained

- **Accuracy:** The ratio of correct predictions to total cases. In a dataset where roughly $26.5\%$ of customers churn, a dummy model that simply guesses "no churn" for everyone will still achieve an accuracy of $73.5\%$. Because of this, we cannot rely on accuracy alone.
- **Recall (Sensitivity):** Out of all the customers who actually left, how many did our model catch?  $$\text{Recall} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Negatives (FN)}}$$
In customer retention, we prioritize high **recall**. Missing a customer who is about to leave is highly expensive, whereas mistakenly sending a loyal customer a discount coupon has a negligible cost.
- **Precision:** When our model flags a customer as a churn risk, how often is it actually correct?  $$\text{Precision} = \frac{\text{True Positives (TP)}}{\text{True Positives (TP)} + \text{False Positives (FP)}}$$
- **ROC-AUC (Area Under the Curve):** A metric ranging from $0.5$ (random guessing) to $1.0$ (perfect separation) that evaluates how well our model distinguishes churners from non-churners across all possible probability thresholds.

## How to Run the Code

1. Install the required Python packages:
```bash
pip install pandas numpy scikit-learn xgboost seaborn matplotlib
```

2. Place your raw dataset file (`WA_Fn-UseC_-Telco-Customer-Churn.csv`) in the folder.

3. Run the Python script:
```bash
python main.py
```

(Note: If the script does not find the real CSV dataset, it will automatically generate a matching synthetic dataset so you can see the code run immediately!)
