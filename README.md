# Inventory Demand Forecasting using Machine Learning

An end-to-end Machine Learning project focused on analyzing historical sales data to forecast future inventory demand. By predicting exact sales trends, this system minimizes inventory holding costs and prevents stockout situations, optimizing the overall supply chain.

## 📌 Project Overview
Accurate demand forecasting is a critical component of modern supply chain management. This project implements and evaluates multiple predictive regression models to capture complex sales patterns based on historical performance, product features, and seasonal data points.

## 🗂️ Project Structure
```text
Inventory_Demand_Forecasting/
│
├── Data/
│   └── train.csv                      # Historical sales training dataset
│
├── results/                           # Visualizations from Exploratory Data Analysis (EDA)
│   ├── Avg sales analysis.png
│   ├── Distribution of sales data.png
│   ├── Variations of socks.png
│   ├── corelation.png
│   └── outliers.png
│
├── .gitignore                         # Prevents tracking virtual environment (venv/)
├── model.py                           # Python script for model building, scaling, and evaluation
├── README.md                          # Project documentation
└── requirements.txt                   # List of Python dependencies
