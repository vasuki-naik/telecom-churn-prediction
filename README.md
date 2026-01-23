# Telecom Churn Prediction 📊  
### A Comparative Machine Learning Study

Predicting customer churn in the telecom industry using multiple machine learning models with performance evaluation and visual analysis.

---

## 📌 Problem Statement

Telecom companies lose significant revenue due to customer churn.  
This project builds a predictive system that identifies customers likely to leave based on their service usage, contract details, and billing behavior.

Early churn detection helps companies:
- Improve retention strategies  
- Reduce customer acquisition costs  
- Increase lifetime value  

---

## 📂 Dataset

**Telco Customer Churn Dataset (IBM Sample Dataset)**  

Contains customer information such as:
- Contract type  
- Monthly charges  
- Tenure  
- Internet services  
- Payment methods  

Target variable:  
`Churn` → Yes / No

---

## 🧠 Models Implemented

| Model | Purpose |
|------|--------|
| Logistic Regression | Baseline linear classifier |
| Random Forest Classifier | Ensemble tree-based model |
| Dummy Classifier | Performance benchmark |

---

## 📊 Evaluation Metrics

All models were evaluated using:

- Accuracy  
- Precision  
- Recall  
- F1 Score  
- ROC-AUC  

Visual diagnostics:
- ROC Curves  
- Confusion Matrices  
- Feature Importance  
- Profit Curve

---

## 📁 Project Structure

```
telecom-churn-prediction/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── src/
│   └── churn_analysis.py
│
├── results/
│   ├── model_comparison_results.csv
│   ├── top_features.csv
│   └── plots/
│       ├── fig1_roc_curves.png
│       ├── fig2_confusion_matrix.png
│       ├── fig3_feature_importance.png
│       ├── fig4_confusion_matrix_optimal_threshold.png
│       └── fig5_profit_curve.png
│
├── README.md
├── .gitignore
└── LICENSE
```

---

## ⚙️ How to Run the Project

1. Clone the repository
```bash
git clone https://github.com/vasuki-naik/telecom-churn-prediction.git
cd telecom-churn-prediction
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the pipeline
```bash
python src/churn_analysis.py
```

---

## 📈 Key Insights

- Random Forest outperformed Logistic Regression across most metrics  
- Contract type, tenure, and monthly charges were the most influential features  
- ROC curves show strong separability between churn and non-churn classes  
- Profit curve highlights optimal business decision thresholds  

All visual outputs are available inside `results/plots/`.

---

## 🧾 Conclusion

This project demonstrates how machine learning can be used to predict customer churn with strong performance and clear business relevance.  
The system is modular, reproducible, and can be extended with:

- Hyperparameter tuning  
- Cross-validation  
- Model deployment  
- Real-time prediction APIs  

---

## 👤 Author

**Vasuki Nagesh Naik**  
IT Student – CMR University  
Bangalore, India  

---

⭐ If you find this project useful, consider starring the repository.
