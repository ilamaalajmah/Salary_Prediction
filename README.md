# Salary Prediction – Multiple Linear Regression

## Project Overview
This project aims to predict employee salaries using Multiple Linear Regression based on different factors such as age, gender, education level, job title, and years of experience.

The goal is to explore salary-related data, identify patterns and relationships between features, and build a machine learning model to predict salaries.

## Dataset
The dataset contains employee information, including:

- **Age:** Employee's age.
- **Gender:** Employee's gender.
- **Education Level:** Highest level of education.
- **Job Title:** Employee's job position.
- **Years of Experience:** Employee's total work experience.
- **Salary:** Employee's salary (Target Variable).

## Tools & Libraries
- Python
- Pandas
- Matplotlib
- Scikit-learn

## Project Workflow

1. **Data Loading:** Load the dataset using Pandas.
2. **Data Exploration:** Explore the dataset, understand its structure, and examine statistical summaries.
3. **Data Cleaning:** Handle missing values and check for duplicates.
4. **Exploratory Data Analysis (EDA):** Analyze salary distributions and relationships between numerical features and salary.
5. **Data Visualization:** Create scatter plots to explore relationships between age, experience, and salary.
6. **Feature Encoding:** Convert categorical variables into numerical representations using mapping and One-Hot Encoding.
7. **Model Training:** Split the data into training and testing sets and train a Multiple Linear Regression model.
8. **Model Evaluation:** Evaluate model performance using MAE, MSE, RMSE, and R² Score.

## Model Performance

The Multiple Linear Regression model achieved the following results:

| Evaluation Metric | Result |
|---|---:|
| MAE | 11,830.84 |
| MSE | 334,744,249.47 |
| RMSE | 18,296.02 |
| R² Score | 0.8618 |

The model achieved an R² Score of approximately **86.18%**, indicating that it explains about 86.18% of the variation in salaries within the test dataset.

## Technologies
Python | Pandas | Matplotlib | Scikit-learn

## Conclusion
This project demonstrates how Multiple Linear Regression can be used to predict employee salaries based on demographic, educational, and professional factors.

The results show promising predictive performance and provide insights into the relationship between employee characteristics and salary.
