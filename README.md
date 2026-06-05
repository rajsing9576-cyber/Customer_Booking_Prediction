# Customer_Booking_Prediction
Customer Booking Prediction Project Overview  Customer Booking Prediction is a machine learning project that predicts whether a customer will complete a booking based on their browsing behavior, travel preferences, and booking-related information. The goal is to help businesses identify potential customers who are likely 





Customer Booking Prediction ✈️
Overview

This project focuses on predicting whether a customer will complete a flight booking based on historical booking data. Using machine learning techniques, the model analyzes customer preferences, travel details, and booking behavior to identify patterns that influence booking completion.

The project includes data preprocessing, exploratory data analysis (EDA), feature engineering, model training, and performance evaluation using a Random Forest Classifier.

Objectives
Analyze customer booking behavior.
Perform data cleaning and preprocessing.
Visualize important booking trends.
Build a machine learning model to predict booking completion.
Evaluate model performance using various metrics.
Dataset Features

The dataset contains customer booking information such as:

Number of passengers
Purchase lead time
Length of stay
Flight duration
Flight hour
Extra baggage preference
In-flight meal preference
Seat preference
Booking completion status (Target Variable)

Target Variable:

booking_complete
1 → Booking Completed
0 → Booking Not Completed
Technologies Used
Python
NumPy
Pandas
Matplotlib
Seaborn
Scikit-learn
Jupyter Notebook
Project Workflow
1. Data Collection
Load customer booking dataset using Pandas.
2. Data Preprocessing
Handle missing values.
Encode categorical features using Label Encoding.
Prepare data for machine learning models.
3. Exploratory Data Analysis (EDA)

Visualizations include:

Histograms
Scatter Plots
Count Plots
Pair Plots
Feature Importance Analysis
4. Model Building

The project uses:

Random Forest Classifier

for predicting booking completion.

5. Model Evaluation

Evaluation metrics:

Accuracy Score
Classification Report
Confusion Matrix
Cross Validation Score
Machine Learning Model
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, Y_train)
Results

The Random Forest Classifier achieved strong predictive performance on both training and testing datasets.

Performance was evaluated using:

Accuracy Score
Cross-Validation Accuracy
Confusion Matrix
Classification Report
Feature Importance

The project identifies the most influential features affecting customer booking decisions through Random Forest feature importance analysis.
