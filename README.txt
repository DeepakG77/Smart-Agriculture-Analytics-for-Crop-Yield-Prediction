
---

# 🌾 Smart Agriculture Analytics for Crop Yield Prediction

## 📌 Overview

This project focuses on predicting crop yield using **Data Analytics and Machine Learning techniques**. By analyzing agricultural data such as crop type, state, season, and input resources (fertilizer, pesticide, area), the system provides accurate yield predictions.

The project demonstrates how data-driven approaches can support **smart farming decisions**, improve productivity, and optimize resource usage.

---

## 🎯 Objectives

* Perform data preprocessing and cleaning
* Analyze agricultural patterns using EDA
* Build a predictive model using **Random Forest Regression**
* Evaluate model performance using standard metrics
* Visualize insights through an interactive dashboard

---

## 📊 Dataset

* Source: **Kaggle**
* Records: **19,689**
* Features: **9**
* Crops: **55**
* States: **30**
* Years: **1997–2020**

### Features:

* Crop
* State
* Season
* Year
* Area
* Fertilizer
* Pesticide

### Target:

* Yield

---

## ⚙️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## 🧠 Machine Learning Model

* **Algorithm:** Random Forest Regressor
* Number of Trees: 200
* Max Depth: 20

---

## 📈 Model Performance

| Metric   | Value           |
| -------- | --------------- |
| MAE      | 1.4913          |
| RMSE     | 3.5999          |
| R² Score | 0.8920          |
| CV R²    | 0.7875 ± 0.0670 |

✅ The model explains **89.2% variance**, showing high accuracy.

---

## 📊 Visualizations

The project includes a dashboard with:

* Actual vs Predicted Yield
* Feature Importance
* Residual Distribution
* Top Crops by Average Yield
* Yield Trend Over Years

---

## 🔮 Sample Predictions

```
Rice   | West Bengal | Kharif | 2020 → 3.860
Wheat  | Punjab      | Rabi   | 2020 → 5.377
Maize  | Karnataka   | Kharif | 2019 → 4.245
```

---

## 📁 Project Structure

```
├── crop_yield.csv
├── main.py
├── preprocessing.py
├── model.py
├── visualization.py
├── crop_yield_dashboard.png
└── README.md
```

---

## 🚀 How to Run

1. Install dependencies:

```
pip install pandas numpy matplotlib seaborn scikit-learn
```

2. Run the project:

```
python main.py
```

3. Output:

* Model performance metrics
* Predictions
* Dashboard visualization

---

## 🔍 Key Insights

* Crop type is the most important factor affecting yield
* Seasonal and regional variations significantly influence production
* Fertilizer and pesticide usage impact yield efficiency
* The model performs consistently across different crops and regions

---

## 🔮 Future Enhancements

* Integrate weather and soil data
* Use advanced models like XGBoost
* Build real-time prediction system
* Develop web/mobile application
* Enhance visualization dashboard

---

## 📚 References

* Python Documentation
* Pandas Documentation
* NumPy Documentation
* Scikit-learn Documentation
* Kaggle Dataset

---

## 👨‍💻 Author
DEEPAK G

---
