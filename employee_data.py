import joblib
import pandas as pd
import seaborn as sn
import matplotlib.pyplot as plt
from imblearn.pipeline import Pipeline
from pandas.plotting import scatter_matrix
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder, OneHotEncoder

data = pd.read_csv('C:/Learning/research/dataset/classification/Employers_data.csv')
numeric_data = data.select_dtypes(include=['number'])
numeric_data = numeric_data.drop("Employee_ID", axis=1)

print(data["Salary"].mean())
print(data["Salary"].std())


target = "Salary"
x = data.drop(target, axis=1)
y = data[target]
x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.8, random_state=42)

num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

gender_values =["Male", "Female"]
department_values = ['HR', 'Finance', 'Marketing', 'Sales', 'Product', 'Engineering']
job_title_values = ["Intern", "Analyst", "Engineer", "Manager", "Executive"]
education_values_level = ["Bachelor", "Master", "PhD"]
location_values = data["Location"].unique()

ord_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
    ('encoder', OrdinalEncoder(categories=[gender_values, job_title_values, education_values_level]))
])

nom_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
    ('encoder', OneHotEncoder(sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num_features', num_transformer, ["Age", "Experience_Years"]),
    ("ordinal_features", ord_transformer, ["Gender", "Job_Title", "Education_Level"]),
    ("nominal_features", nom_transformer, ["Location", "Department"]),
])

reg = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ("regressor", LinearRegression())
])
reg.fit(x_train, y_train)
y_pred = reg.predict(x_test)

print("MAE {}".format(mean_absolute_error(y_test, y_pred)))
print("MSE {}".format(mean_squared_error(y_test, y_pred)))
print("R2 {}".format(r2_score(y_test, y_pred)))

y_train_pred = reg.predict(x_train)
y_test_pred = reg.predict(x_test)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print("Train R2 {}".format(train_r2))
print("Test R2 {}".format(test_r2))
print("chenh lech R2:", abs(train_r2 - test_r2))

salary_mean = y_test.mean()
mae = mean_absolute_error(y_test, y_test_pred)
print("median salary {}".format(salary_mean))
print("mae {}".format(mae))
print("MAE (%) so voi trung binh", (mae / salary_mean) * 100)

joblib.dump(reg, 'C:/Learning/research/employee_data.pkl')