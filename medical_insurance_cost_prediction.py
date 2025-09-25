import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

insurance_dataset = pd.read_csv('/content/insurance.csv')

insurance_dataset.replace({'sex':{'male':0,'female':1}}, inplace=True)
insurance_dataset.replace({'smoker':{'yes':0,'no':1}}, inplace=True)
insurance_dataset.replace({'region':{'southeast':0,'southwest':1,'northeast':2,'northwest':3}}, inplace=True)

X = insurance_dataset.drop(columns='charges', axis=1)
Y = insurance_dataset['charges']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

regressor = LinearRegression()
regressor.fit(X_train, Y_train)

training_data_prediction = regressor.predict(X_train)
print('R squared (train): ', metrics.r2_score(Y_train, training_data_prediction))

test_data_prediction = regressor.predict(X_test)
print('R squared (test): ', metrics.r2_score(Y_test, test_data_prediction))

print("\nEnter details to predict insurance cost:")

age = int(input("Enter age: "))
sex = input("Enter sex (male/female): ").strip().lower()
bmi = float(input("Enter BMI value: "))
children = int(input("Enter number of children: "))
smoker = input("Smoker? (yes/no): ").strip().lower()
region = input("Enter region (southeast/southwest/northeast/northwest): ").strip().lower()

sex = 0 if sex == 'male' else 1
smoker = 0 if smoker == 'yes' else 1
region_mapping = {'southeast':0, 'southwest':1, 'northeast':2, 'northwest':3}
region = region_mapping.get(region, 0)

input_data = (age, sex, bmi, children, smoker, region)
input_data_as_numpy_array = np.asarray(input_data).reshape(1,-1)

prediction = regressor.predict(input_data_as_numpy_array)
print("\nThe estimated insurance cost is USD {:.2f}".format(prediction[0]))
