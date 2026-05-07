# Customer Segmentation Project

## Overview
This project performs customer segmentation using KMeans clustering based on customer income and spending behavior.

The goal is to identify different customer groups and generate business insights for targeted marketing strategies.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

---

## Features

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Feature scaling
- Elbow method for optimal cluster selection
- KMeans clustering
- Cluster visualization
- Business insights generation
- Model saving using Joblib

---

## Dataset

Mall Customers Dataset containing:
- Customer ID
- Gender
- Age
- Annual Income
- Spending Score

---

## Visualizations

The project generates:
- Age distribution graph
- Income vs Spending scatter plot
- Elbow method graph
- Customer segmentation graph

---

## Business Insights

- Premium customers were identified based on high income and high spending behavior.
- Some wealthy customers showed low spending tendencies, indicating cautious buying behavior.
- Discount-driven customer groups were identified using spending patterns.
- Customer segmentation helps improve targeted marketing strategies.

---

## Output Files

- customer_segments_output.csv
- kmeans_model.pkl
- scaler.pkl
- segmentation graphs inside visuals folder

---

## Future Improvements

- Add Streamlit dashboard
- Compare multiple clustering algorithms
- Deploy as a web application
- Use larger real-world datasets

---

## Conclusion

This project demonstrates how machine learning clustering techniques can be used to understand customer behavior and support business decision-making.