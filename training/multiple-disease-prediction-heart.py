import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

heart_df = pd.read_csv("..\\data\\raw\\heart.csv")

#heart_df.head()
#heart_df.shape
print(heart_df.info())
print(heart_df.isnull().sum())
print(heart_df.describe())
print(heart_df["target"].value_counts())
print(heart_df.groupby("target").mean(numeric_only=True))

X = heart_df.drop("target", axis=1)
Y = heart_df["target"]

x_train, x_test, y_train, y_test = train_test_split(X, Y,
                                                    test_size=0.2,
                                                    stratify=Y,
                                                    random_state=2)


model = LogisticRegression()
model.fit(x_train, y_train)

# Evaluation
x_train_prediction = model.predict(x_train)
training_data_accuracy = accuracy_score(y_train, x_train_prediction)

x_test_prediction = model.predict(x_test)
testing_data_accuracy = accuracy_score(y_test, x_test_prediction)


input_data = (62,0,0,140,268,0,0,160,0,3.6,0,2,2)

# changing input data to a numpy array
input_data_as_numpy_array = np.asarray(input_data)

# reshape the numpy array
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

prediction = model.predict(input_data_reshaped)
print(prediction)


if (prediction[0] == 0):
  print("The Person does not have Parkinsons Disease")

else:
  print("The Person has Parkinsons")
  
# Saving
pickle.dump(model, open("..\\models\\heart_model.sav", 'wb'))
