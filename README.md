# Online Retail Customer Churn Prediction

This project builds a binary classification model to predict which customers of an online retail store are likely to churn. The goal is to identify at‑risk customers early so the business can target them with retention offers and reduce revenue loss. 

---

## 1. Project Overview

An online retailer provided a synthetic customer dataset with information on demographics, purchasing behavior, service interactions, marketing engagement, and a churn label. The task is to: 

- Explore the data and understand key patterns related to churn.  
- Build and compare multiple machine learning models.  
- Select and tune a model optimized for **Recall** (catching churners).  
- Translate model results into business‑oriented recommendations.

---

## 2. Dataset

The dataset contains **1,000 customers** and **15 columns**: 

- **Customer_ID** – Unique customer identifier (dropped for modelling).  
- **Age, Gender, Annual_Income** – Demographic information.  
- **Total_Spend, Years_as_Customer, Num_of_Purchases, Average_Transaction_Amount** – Purchasing behavior.  
- **Num_of_Returns, Num_of_Support_Contacts, Satisfaction_Score** – Post‑purchase behavior and service interactions.  
- **Last_Purchase_Days_Ago** – Recency of last purchase.  
- **Email_Opt_In, Promotion_Response** – Marketing engagement.  
- **Target_Churn** – Binary target indicating whether the customer churned. 

There are **no missing values and no duplicate rows** in the dataset. 

---

## 3. Exploratory Data Analysis (EDA)

Key findings from EDA: 

- Customers are mostly **middle‑aged** (~43 years on average) with a broad income range (20k–199k dollars).  
- Spending is **right‑skewed**: most customers spend a few thousand per year, while a smaller group spends close to 10,000 dollars (high‑value shoppers).  
- Most customers make only a few **returns** and **support contacts**, but a small segment has many returns/contacts, potentially indicating quality or satisfaction issues.  
- Satisfaction scores are centered around **3/5**, suggesting moderate satisfaction with room for improvement.  
- **Churn rate** in this dataset is around 52%, so the classes are not perfectly balanced and Recall becomes important. 

EDA suggests that churn is likely driven by a combination of features (recency, spend, satisfaction, engagement) rather than a single dominant variable. 

---

## 4. Data Preparation

- Dropped **Customer_ID** (identifier only).  
- Encoded categorical variables (e.g., Gender, Promotion_Response) using label encoding.  
- Converted boolean columns (**Email_Opt_In, Target_Churn**) to 0/1.  
- Split the dataset into **train** and **test** sets using a **70:30** split. 

---

## 5. Models and Evaluation

The following models were trained and evaluated: 

- **DecisionTreeClassifier**  
- **AdaBoostClassifier**  
- **XGBClassifier**

Performance was compared using: 

- Accuracy  
- Precision  
- Recall (primary focus)  
- F1‑score  

### 5.1 Base model comparison

On the **training set**, Decision Tree and XGBoost achieved perfect scores (1.0 across all metrics) but dropped sharply on the **test set**, indicating clear **overfitting**. 

AdaBoost showed **more modest training performance** and a **smaller gap** on the test set, suggesting better generalization. On the initial test run, AdaBoost achieved a Recall of about **0.73**, correctly identifying roughly 73% of churners. 

Because the business goal is to **catch churners**, models were compared primarily on **test Recall** and **F1**, not just on training scores. 

---

## 6. Model Selection and Hyperparameter Tuning

Based on the base comparison: 

- Decision Tree and XGBoost were **rejected** for deployment due to severe overfitting.  
- **AdaBoostClassifier** was selected as the primary model for tuning because it provided the best balance between Recall and generalization.  

Hyperparameter tuning (using `RandomizedSearchCV`) focused on key parameters such as: 

- `n_estimators`  
- `learning_rate`  
- Shallow tree depth and regularization for the base estimator  

### 6.1 Tuned AdaBoost results

After tuning: 

- The tuned AdaBoost model achieved a **Recall of ~0.90** on the test set, correctly identifying about **90% of churners**.  
- This high‑recall configuration accepts more false positives, which is appropriate when missing a churner is more costly than incorrectly flagging a non‑churner.  
- Accuracy and Precision are lower than a balanced model, but the trade‑off is intentional to support **proactive retention**.  

---

## 7. Feature Importance and Interpretability

Using the tuned AdaBoost model’s feature importances: 

- **Average_Transaction_Amount** emerged as the most important feature (importance ≈ 0.35).  
- Other important features include **Age, Last_Purchase_Days_Ago, Annual_Income, Years_as_Customer, Total_Spend**.  

These features capture **customer value, engagement, and recency**, aligning well with business intuition about why customers stay or leave. 

(Optional in notebook) SHAP or additional interpretability tools can further explain how each feature contributes to individual churn predictions. 

---

## 8. Business Insights and Recommendations

Based on the model and EDA: 

- Treat the model’s churn score as a **risk signal**:  
  - Use it to generate weekly lists of high‑risk customers for targeted outreach.  
  - Accept more false positives to avoid missing high‑risk churners.  
- Since **Average_Transaction_Amount** is highly important, review pricing and discount strategies for high‑risk customers; targeted promotions may help retain price‑sensitive segments.  
- Reward **frequent purchasers** (high Num_of_Purchases / Total_Spend) with loyalty programs or premium membership benefits to encourage long‑term retention.  
- For customers with **low satisfaction** and **long time since last purchase**, trigger actions like apology emails, feedback requests, or priority support to address pain points and re‑engage them.  
- Consider ongoing A/B tests for different retention offers, using the churn model to prioritize which customers receive which strategy.  

---

## 9. Repository Structure

Suggested structure for this repository:

```text
Online-Retail-Customer-Churn-Prediction
├── Data/
│ └── online_retail_churn.csv # (if shareable, or keep local)
├── Notebook/
│ └── Online_Retail_Customer_Churn.ipynb
├── Report/
│ └── Online_Retail_Customer_Churn_Report.pdf
├── src/
│ └── model_training.py # optional script version
├── README.md
└── requirements.txt
```

---

## 10. How to Run

1. Clone the repository and move into the project folder.  

2. Create and activate a virtual environment (optional but recommended).  

3. Install dependencies:  
```bash
pip install -r requirements.txt
```

4. Open the notebook:

```bash
jupyter notebook notebooks/Online_Retail_Customer_Churn.ipynb
```

5. Run the notebook cells in order to reproduce EDA, modelling, and results. 

---

## 11. Future Work

Possible next steps: [file:124]

- Explore additional models (e.g., Random Forest, Gradient Boosting) with careful regularization.  
- Experiment with **cost‑sensitive learning** to directly encode the higher cost of missed churners.  
- Add **time‑based features** (e.g., purchase trends, rolling spend) if longitudinal data is available.  
- Integrate the model into a production pipeline that scores customers daily or weekly.  




