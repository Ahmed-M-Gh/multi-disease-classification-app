import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import pickle as pk

diabetes_df = pd.read_csv("..\\data\\raw\\diabetes.csv")

#diabetes.head()
#diabetes_df.shape
#diabetes_df.describe()
print(diabetes_df["Outcome"].value_counts())
print(diabetes_df.groupby("Outcome").mean())

X = diabetes_df.drop("Outcome", axis=1)
Y = diabetes_df["Outcome"]

# train - test - splitting
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)
#x_train.shape

# Training model
classifier = svm.SVC(kernel="linear")

classifier.fit(x_train, y_train)

# model evaluation
x_train_pred = classifier.predict(x_train)
training_data_accuracy = accuracy_score(x_train_pred, y_train)

x_test_pred = classifier.predict(x_test)
testing_data_accuracy = accuracy_score(x_test_pred, y_test)


input_data = (5,166,72,19,175,25.8,0.587,51)

# changing the input_data to numpy array
input_data_as_numpy_array = np.asarray(input_data)

# reshape the array as we are predicting for one instance
input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

prediction = classifier.predict(input_data_reshaped)
print(prediction)

if (prediction[0] == 0):
  print('The person is not diabetic')
else:
  print('The person is diabetic')
  

# sabing
pk.dump(classifier, open("..\\models\\diabetes_model.sav", "wb"))