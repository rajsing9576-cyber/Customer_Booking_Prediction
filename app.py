import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier


data = pd.read_csv('customer_booking.csv', encoding='latin1')

data.head()
data.shape
data.isnull().sum()



# Data Visualization
data.hist(bins=50, figsize=(15,8))
plt.show()

plt.scatter(data['flight_hour'],data['flight_duration'], alpha=0.3)
plt.xlabel('Flight_hour')
plt.ylabel('Flight_duration')
plt.title('Flight_hour vs Flight_duration')
plt.show()


plt.bar(data['num_passengers'], data['booking_complete'])
plt.xlabel('Number of Passengers')
plt.ylabel('Booking_Complete')
plt.title('Number of Passengers vs Booking_Complete')
plt.show()

sns.countplot(x='purchase_lead', data=data)
plt.title('Count of Purchase_lead')
plt.show()

sns.pairplot(data[['purchase_lead','length_of_stay','wants_extra_baggage','flight_duration','wants_in_flight_meals']],hue='purchase_lead')
plt.show()


X = data.drop('booking_complete', axis=1)
Y = data['booking_complete']

print(X)
print(Y)

# Convert the Categorical Columns to Numerical Columns
le = LabelEncoder()

categorical_columns = [
    "sales_channel",
    "trip_type",
    "flight_day",
    "route",
    "booking_origin"

]

for col in categorical_columns:
    data[col] = le.fit_transform(data[col])

data.head()


X_train,X_test,Y_train,Y_test = train_test_split(X,Y, test_size=0.3, random_state=42)
print(X.shape)
print(X_train.shape)
print(X_test.shape)
print(Y_train.shape)
print(Y_test.shape)



RandomForestClassifier = RandomForestClassifier()
RandomForestClassifier.fit(X_train, Y_train)
train_data = RandomForestClassifier.predict(X_train)
training_data_accuracy = accuracy_score(Y_train, train_data)
print("Accuracy on training data:", training_data_accuracy)
test_data = RandomForestClassifier.predict(X_test)
testing_data_accuracy = accuracy_score(Y_test,test_data)
print("Accuracy on testing data:", testing_data_accuracy)

