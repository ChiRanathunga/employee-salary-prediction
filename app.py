import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,r2_score,root_mean_squared_error

df = pd.read_csv('Salary_dataset.csv')

print(df.head())
df.info()
print(df.isnull().sum())

#Feature selection
X = df[['YearsExperience']]
y = df['Salary']

#Train/Test Split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

#Model create

LRmodel = LinearRegression(positive=True)
 
LRmodel.fit(X_train,y_train)

LR_pred = LRmodel.predict(X_test) 

#Evaluations

mae = mean_absolute_error(y_test,LR_pred)
r2 = r2_score(y_test,LR_pred)
rmse = root_mean_squared_error(y_test,LR_pred)

print(f"MAE: ${mae:.2f}")
print(f"RMSE: ${rmse:.2f}")
print(f"R2 Score: ${r2:.2f}")

#Visualization 

plt.figure(figsize=(6,6))

plt.scatter(y_test,LR_pred,alpha=0.7)

plt.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max()],'r--')

plt.xlabel("Actual Salary")
plt.ylabel("Prediction Salary")
plt.title("Actual vs Predicted Salary")
plt.tight_layout()
plt.show()