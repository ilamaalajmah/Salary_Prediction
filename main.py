import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. Load Data
df = pd.read_csv('Salary Data.csv')


# 2. Data Exploration
print(df.head())
print(df.tail())

print("Data Shape:", df.shape)

print(df.describe())
df.info()

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())


# 3. Check Duplicates
print("\nDuplicates:", df.duplicated().sum())


# 4. Salary Statistics
print("\nSalary Statistics")

print("Max:", df['Salary'].max())
print("Min:", df['Salary'].min())
print("Mean:", df['Salary'].mean())
print("Median:", df['Salary'].median())
print("Mode:", df['Salary'].mode()[0])


# 5. Correlation
print("\nCorrelation with Salary")

print(
    df.corr(numeric_only=True)['Salary']
    .sort_values(ascending=False)
)


# 6. Data Visualization
plt.scatter(df['Years of Experience'], df['Salary'])
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Years of Experience vs Salary")
plt.show()

plt.scatter(df['Age'], df['Salary'])
plt.xlabel("Age")
plt.ylabel("Salary")
plt.title("Age vs Salary")
plt.show()


# 7. Handle Missing Values

numerical_cols = ['Age', 'Years of Experience', 'Salary']

for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = ['Gender', 'Education Level', 'Job Title']

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())


# 8. Encoding Categorical Features

edu_map = {
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3
}

df['Education_ord'] = df['Education Level'].map(edu_map)

df = pd.get_dummies(
    df,
    columns=['Gender', 'Job Title'],
    drop_first=True,
    dtype=int
)


# 9. Define Features and Target

X = df.drop(
    columns=['Salary', 'Education Level']
)

Y = df['Salary']


# 10. Split Data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)


# 11. Train Model

model = LinearRegression()

model.fit(X_train, y_train)


# 12. Make Predictions

predictions = model.predict(X_test)


# 13. Model Evaluation

print("\n========== Model Evaluation ==========")

print("MAE:", mean_absolute_error(y_test, predictions))

print("MSE:", mean_squared_error(y_test, predictions))

print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)

print("R2 Score:", r2_score(y_test, predictions))


# 14. Compare Actual vs Predicted

results = pd.DataFrame({
    'Actual Salary': y_test.values,
    'Predicted Salary': predictions
})

print("\nActual vs Predicted:")
print(results.head(10))


# 15. Model Coefficients

coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nModel Coefficients:")
print(coefficients.sort_values(
    by='Coefficient',
    ascending=False
))
