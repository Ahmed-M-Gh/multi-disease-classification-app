import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn  import svm
from sklearn.metrics import accuracy_score
import pickle

parkinsons_df = pd.read_csv("..\\data\\raw\\parkinsons.csv")

#parkinsons_df.head()
#parkinsons_df.shape
print(parkinsons_df.info())
print(parkinsons_df.isnull().sum())
print(parkinsons_df.describe())
print(parkinsons_df["status"].value_counts())
print(parkinsons_df.groupby("status").mean(numeric_only=True))

X = parkinsons_df.drop(["name", "status"], axis=1)
Y = parkinsons_df["status"]

x_train, x_test, y_train, y_test = train_test_split(X, Y,
                                                    test_size=0.2,
                                                    stratify=Y,
                                                    random_state=2)


model = svm.SVC(kernel="linear")
model.fit(x_train, y_train)

# Evaluation
x_train_prediction = model.predict(x_train)
training_data_accuracy = accuracy_score(y_train, x_train_prediction)

x_test_prediction = model.predict(x_test)
testing_data_accuracy = accuracy_score(y_test, x_test_prediction)


input_data = (197.07600,206.89600,192.05500,0.00289,0.00001,0.00166,0.00168,0.00498,0.01098,0.09700,0.00563,0.00680,0.00802,0.01689,0.00339,26.77500,0.422229,0.741367,-7.348300,0.177551,1.743867,0.085569)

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
pickle.dump(model, open("..\\models\\parkinson_model.sav", 'wb'))
