Customer Churn Prediction

Project Overview



This project uses machine learning to predict customer churn in the telecommunications industry.



Dataset



IBM Telco Customer Churn dataset containing 7,043 customer records.



Machine Learning Models

Logistic Regression

Random Forest

XGBoost

Final Selected Model



Logistic Regression



Evaluation Results

ROC-AUC: 0.8414

F1-score: 0.6108

Project Files

final\_predictions\_report.ipynb – Model development and evaluation

customer\_churn\_model.pkl – Saved model

predict\_new.py – Prediction script

new\_customers.csv – Sample customer input

predictions.csv – Generated predictions

How to Run



Install the required packages:



bash

pip install pandas numpy scikit-learn xgboost joblib





Run the prediction script:



bash

python predict\_new.py



Conclusion



The project demonstrates how machine learning can help telecommunications companies identify customers at risk of leaving and improve customer retention strategies.

