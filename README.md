# Project 4: Prediction of Agriculture Crop Production in India

## Company
**UCT (Universal Computer Technology)**  
Machine Learning Internship Project

---

## Background
India is the second largest country in the world with a population of over 1.3 billion people. Agriculture is the backbone of India's economy, and millions of people depend on it as their primary livelihood. Accurate prediction of crop production helps farmers, government bodies, and agricultural organizations make informed decisions about resource planning, food security, and policy making.

---

## Problem Statement
Agriculture in India faces several challenges including unpredictable weather, rising costs, and inefficient resource allocation. Without accurate production forecasts, farmers and policymakers cannot plan effectively. This project aims to build a Machine Learning model that predicts crop production in India based on historical data from 1993 to 2014, helping stakeholders make data-driven decisions.

---

## Dataset
- **Source:** data.gov.in (Government of India Open Data Portal)
- **Time Period:** 1993 – 2014
- **Original Shape:** 429 rows × 25 columns (Wide Format)
- **After Reshape:** 4272 rows × 5 columns (Long Format)

### Columns:
| Column | Description |
|---|---|
| Particulars | Crop name and category |
| Frequency | Annual measurement type |
| Unit | Unit of measurement |
| Year | Year of production (1993–2014) |
| Production | Production value (in million tonnes) |

---

## Project Structure
```
project-4-agriculture/
│
├── data/
│   ├── produce.csv                  # Main dataset
│   ├── yearwise_production.png      # Graph 1
│   ├── top10_crops.png              # Graph 2
│   └── actual_vs_predicted.png      # Graph 3
│
├── notebooks/
│   └── crop_prediction.py           # Main ML code
│
└── README.md
```

---

## Steps Performed

### 1. Data Loading
Loaded the CSV file using pandas and explored the basic structure — shape, column names, and first few rows.

### 2. Data Reshaping (Wide to Long Format)
The original dataset had years as separate columns (3-1993, 3-1994 ... 3-2014). This was converted into a proper long format where each row represents one crop in one year, making it suitable for ML modeling.

### 3. Data Cleaning
- Removed rows with missing Production values
- Converted Production column to numeric type
- Final clean dataset: 4272 rows

### 4. Exploratory Data Analysis (EDA)
- Plotted year-wise total production trend (1993–2014)
- Identified top 10 crops by total production

### 5. Feature Engineering
- Encoded crop names using LabelEncoder (text → numbers)
- Features used: Crop (encoded), Year
- Target variable: Production

### 6. Train-Test Split
- Training set: 3417 rows (80%)
- Testing set: 855 rows (20%)

### 7. Model Building
Used **Random Forest Regressor** with 100 decision trees.  
Reason: Random Forest handles non-linear data well, is robust to outliers, and gives reliable results with minimal tuning.

### 8. Model Evaluation
| Metric | Value |
|---|---|
| Mean Absolute Error (MAE) | 122.77 |
| R2 Score | 0.97 |

R2 Score of 0.97 means the model explains 97% of the variance in crop production — a strong result.

### 9. Visualization
Generated 3 graphs:
- Year-wise production trend
- Top 10 crops by production
- Actual vs Predicted production scatter plot

---

## Technologies Used
| Tool | Purpose |
|---|---|
| Python 3.13 | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | ML model building and evaluation |
| VS Code | Development environment |

---

## Results
The Random Forest model achieved an **R2 Score of 0.97**, meaning it can predict India's crop production with 97% accuracy based on crop type and year. This model can be used by agricultural departments to forecast production and plan resource distribution accordingly.

---

## My Learnings
- Learned how to handle real-world messy data (nested ZIP files, wide format data)
- Understood the importance of data reshaping before applying ML
- Learned the difference between MAE and R2 Score as evaluation metrics
- Understood how Random Forest works and why it is suitable for regression problems
- Gained hands-on experience with the complete ML pipeline — from raw data to final predictions

---

## Author
**Internship at UCT**  
Machine Learning Intern  
March 2026