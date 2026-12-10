#list of imports and downloads below.
from tkinter import _test

import pandas as pd
import numpy as np
import re
import string
from sklearn.preprocessing import MinMaxScaler
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import confusion_matrix
from sklearn.datasets import make_classification
from joblib import dump
from pathlib import Path
import time
import psutil
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model 
import tempfile
import os

#the reference below was studied to help me with my project, it was a great resource for me to learn about machine learning and neural networks and I used it from my machine learning module
#O'Reilly, A. G. (2026). Moodle. Retrieved from Hands-on Machine Learning with Scikit-learn, Keras and TensorFlow: file:///C:/Users/aisli/Downloads/Hands-On_Machine_Learning_with_Scikit-Learn-Keras-and-TensorFlow-2nd-Edition-Aurelien-Geron.pdf

#refernce for reading in csv code, https://www.geeksforgeeks.org/pandas/reading-csv-files-in-python/
#reference for encoding line, https://docs.python.org/3/library/csv.html
#reading in csv file with user profiles, encoding is latin-1 to avoid errors with special characters
user_data = pd.read_csv('raw_user_profiles.csv', encoding='latin-1')

print(user_data)
user_data.head() #first 5 records from 0-4 and last 5 records
#starting preprocessing and cleaning the dataset
#reference for pre-processing and cleaning the dataset, https://www.geeksforgeeks.org/data-analysis/data-preprocessing-machine-learning-python/
print("sum of duplicates", user_data.duplicated().sum()) #checking for duplicate records
#user_data = user_data.drop_duplicates() #removing any duplicate records, not needed theres none

user_data.info() #prints all the columns and lists the number of null values
print("null values", user_data.isnull().sum()) #prints the columns with the count of null values
#user_data = user_data.dropna() #removes null values, reference, https://www.w3schools.com/python/pandas/pandas_cleaning_empty_cells.asp

#the links below i used to help me with the feature selection part of my project
#https://pandas.pydata.org/docs/getting_started/intro_tutorials/03_subset_data.html
#https://pandas.pydata.org/docs/reference/api/pandas.Series.astype.html
#https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html
features = ['account_age_days', 'profile_completeness', 'followers_count', 'following_count', 'posts_count', 'is_private', 'is_verified', 'profile_picture', 'profile_banner', 'has_bio', 'has_website', 'has_location']
print(features) #printing the features selected for the dataset

X =user_data[features] #selecting the features for the dataset

print(X)

#setting the target variable as is_fake 
y =user_data['is_fake'].astype(int) #setting the target variable as is_fake and converting it to integer type
#class distribution analysis
print("How many real or fake profiles are in my dataset:", y.value_counts()) #counting how many true or false values are in the target variable Y(is_fake)

#used the following link to be able to convert true or false to the values 0 and 1, using astype(int), https://www.geeksforgeeks.org/python/map-true-false-to-1-0-in-a-pandas-dataframe/
#Boolean Encoding the features i have choosen from ym dataset and assigned to the variabke X
#reference: https://www.geeksforgeeks.org/python/python-pandas-dataframe-copy-function/
X =user_data[features].copy() #making a copy of my features dataset here before encoding the booleans 
x_booleans = X.select_dtypes(include="bool").columns #using this to find columns containing boolean values, used the following resource to complete this, https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.select_dtypes.html
X[x_booleans] = X[x_booleans].astype(int) #converted only yht columns containing boolean values to int values that being of 0 for false and 1 for true, used the following resource to complete this, https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.astype.html
print("this is working", X)

#train, test and validation split of the features dataset
#code reference for straify = Y, https://realpython.com/train-test-split-python-data/
#created 80%training and 20% testing within my dataset. 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y) #splitting the dataset into 80% training and 20% testing

print("Testing dataset is split into 80% training anf 20% testing")
print(X_train.shape)
print(X_test.shape) #confirming it is split 80/20

#reference for scaler code, https://scikit-learn.org/stable/modules/neural_networks_supervised.html
#scaling my features dataset as an MLP is sensitive to feature scaling
scaler = StandardScaler() #creates the scaler
scaler.fit(X_train) #fitting only the training dataset, mean and standard deviation are calculated on this line of my code
X_train = scaler.transform(X_train) #applying transform to the traiining dataset
X_test = scaler.transform(X_test) #applying tranform to the testing dataset

#transfering test profiles to my raspberry pi for my forensic investigation
#reference, https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html
#reference, https://statisticsglobe.com/write-pandas-dataframe-csv-file-python
#refernce, https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.to_csv.html
#test_profile = pd.DataFrame(X_test, columns=features) #this line creates a dataframe that has my testing features (the 20% reserved for testing) which i have scaled
#test_profile["orig_index"] = y_test.index.to_numpy() #keeping an original copy of the dataset for my forensic investigation
#test_profile["is_fake"] = y_test.to_numpy() #profile classifications
#test_profile.to_csv("test_profiles_raspberrypi.csv", index=False) #transferring my test dataset to my raspberry pi
#print("transfer of test data successful")

#################################
#creating first neural network model, MLP
#reference, https://realpython.com/python-ai-neural-network/
#reference, https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
print("MLP Neural Network Model")
nn_fakeprofiles = MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', max_iter=300, random_state=42, early_stopping=True)

#measuring the models training time
#reference, https://docs.python.org/3/library/time.html
#reference, https://docs.python.org/3/library/timeit.html
start_time = time.time() #starting timer before my mlp neural network runs

nn_fakeprofiles.fit(X_train, y_train) #training the neural network

end_time = time.time() #ending timer so i can tell how long it takes to run mlp neural network
mlp_nn_training_time = end_time - start_time #allows me to see how long it actually took to run the model
print("MLP neural network training time:", mlp_nn_training_time)

print(classification_report(y_test, nn_fakeprofiles.predict(X_test))) #classification report showing overall results of the model


#MLP neural network confusion matrix
#adapted from https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html#sklearn.metrics.ConfusionMatrixDisplay.from_predictions
Y_pred = nn_fakeprofiles.predict(X_test) #line 77 already trains the model, creating the confusion matrix below and added labels
ConfusionMatrixDisplay.from_predictions(y_test, Y_pred, display_labels=["real", "fake"])
plt.title("MLP neural network confusion matrix")
plt.show()

#MLP neural network normalised confusion matrix
#also getting the false positive rate from the confusion matrix
#i prefer this way as the values are easier to read as they are directly beside their headings
#adapted from https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
#adapted from https://www.geeksforgeeks.org/machine-learning/false-positive-rate/
tn, fp, fn, tp = confusion_matrix(y_test, Y_pred).ravel().tolist()
(tn, fp, fn, tp)
print("True Negatives:", tn, "False Positives:", fp, "False Negatives:", fn, "True Positives:", tp)
fpr = fp / (fp + tn)
print(f"False Positive Rate: {fpr:.2f}")

#trying to find out the soze of my MLP neural network model 
#adapted from https://codemia.io/knowledge-hub/path/sklearn_dumping_model_using_joblib_dumps_multiple_files_which_one_is_the_correct_model
dump(nn_fakeprofiles, 'mlp_fakeprofiles_model.joblib') #saving the model to a file using joblib
#adapted from https://www.digitalocean.com/community/tutorials/how-to-get-file-size-in-python
file_path = Path('mlp_fakeprofiles_model.joblib') #finding the file path of my model
file_size = file_path.stat().st_size # file size in bytes
print(f"The file size is: {file_size} bytes") #finding the actual size of my MLP neural network model

#measuring the latency of my MLP neural network model
#adapted from https://younsess-elbrag.medium.com/measuring-neural-network-performance-latency-and-throughput-on-gpu-5d54657871f0
process = psutil.Process()

start_time = time.time() #start time of the model, monitoring this before making a prediction
predictions = nn_fakeprofiles.predict(X_test) #making predictions on the test set
end_time = time.time() #end time of the model, monitoring this after making a prediction


latency = end_time - start_time #working how long it took to process the profiles  
print(f"Latency:", latency) 

######################################
#starting autoencoder neural network model
print("Autoencoder Neural Network Model")
#adapted from https://www.tensorflow.org/tutorials/generative/autoencoder

#reference from https://pandas.pydata.org/docs/reference/api/pandas.Series.to_numpy.html
train_labels = (y_train == 0).to_numpy()  #labels for real profiles and changes it to an array

X_train_labels = X_train[train_labels] #selecting real profiles 

#real profiles training and testing 
X_real_profiles_train, X_real_profiles_values = train_test_split(X_train_labels, test_size=0.2, random_state=42) #splitting the real profiles into 80% training and 20% testing

#reference from https://docs.python.org/3/builtins/functions.html#len
#reference from https://docs.python.org/3/tutorial/datastructures.html
print("Real profile data for training autoencoder neural network model:", len(X_train_labels)) #len is counting the number of real profiles im using to train the model

#adapted from, https://faroit.com/keras-docs/2.1.2/getting-started/functional-api-guide/
inputs = keras.Input(shape=(12,)) #input layer for 12 features i selected
#adapted from, https://faroit.com/keras-docs/2.1.2/getting-started/functional-api-guide/
#adapted from, https://blog.keras.io/building-autoencoders-in-keras.html
encoded = layers.Dense(8, activation='relu')(inputs) #8 neurons compressing the data

encoded = layers.Dense(4, activation='relu')(encoded) #4 neurons compressing the data 

decoded = layers.Dense(8, activation='relu')(encoded) #8 neurons reconstructing the data 
#adapted from, https://keras.io/api/layers/activations/
decoded = layers.Dense(12, activation='linear')(decoded) #12 features being reconstructed using linear activation  

#adapted from, https://keras.io/guides/functional_api/
aenn_model = keras.Model(inputs=inputs, outputs=decoded) #creating my autoencoder neural network by connecting the inputs and outputs

aenn_model.summary() #displaying my model 

#autoencoder neural network model split for testing and training profiles
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
X_train_labels = X_train[train_labels] #selecting the real profiles
#adapted from https://keras.io/api/models/model_training_apis/
X_real_profiles_train, X_real_profiles_values = train_test_split(X_train_labels, test_size=0.2, random_state=42) #splitting the real profiles into 80% training and 20% testing

#adapted from, https://keras.io/api/models/model_training_apis/
aenn_model.compile(optimizer='adam', loss='mse') #training the model using adam optimiser and mse mean squared error 

##measuring the autoencoder neural network models training time
#reference, https://docs.python.org/3/library/time.html
#reference, https://docs.python.org/3/library/timeit.html
start_time = time.time() #timing how long it takes to train the autoencodeer neural network

history = aenn_model.fit(X_real_profiles_train, X_real_profiles_train, batch_size=32, epochs=20, validation_data=(X_real_profiles_values, X_real_profiles_values), shuffle=True) #training the autoencoder neural network model

end_time = time.time() #stopping the timer for training my autoencoder neural network model
aenn_model_training_time = end_time - start_time
print("autoencoder neural network training time:", aenn_model_training_time)
reconstruction = aenn_model.predict(X_real_profiles_train) #making predictions on the training dataset by reconstructing test profiles

train_mse = np.mean(np.power(X_real_profiles_train - reconstruction, 2), axis=1) #calculating the mean squared error for the training dataset

print("reconstruction errors:", np.mean(train_mse)) #printing the mean of the reconstruction errors for the training dataset

#adapted from, https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection
values_reconstruction = aenn_model.predict(X_real_profiles_values) #making predictions on the testing dataset

values_mse = np.mean(np.power(X_real_profiles_values - values_reconstruction, 2), axis=1) #calculating the mean squared error for the testing dataset

#calculate the threshold of the autoencoder neural network at 95th percentile 
#adapted from, https://numpy.org/devdocs//reference/generated/numpy.percentile.html
threshold = np.percentile(values_mse, 95)
#print threshold
print("threshold for autoencoder neural network:", threshold)

#measuring latency
#adapted from, https://younsess-elbrag.medium.com/measuring-neural-network-performance-latency-and-throughput-on-gpu-5d54657871f0
#adspted from, https://docs.python.org/3/library/time.html
#reference, https://docs.python.org/3/library/timeit.html
start_time = time.time() #time recording before training model 

#adapted from, https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection
#test profiles using the trained autoencodeer 
test_reconstruction = aenn_model.predict(X_test)

#mean squared reconstruction error calculated below for every test profile
#adapted from, https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection
test_loss = tf.keras.losses.mse(test_reconstruction, X_test)

#using anomaly threshold i am classifiying profiles as real or fake
#adapted from, https://www.tensorflow.org/tutorials/generative/autoencoder#third_example_anomaly_detection
aenn_predictions = tf.cast(test_loss > threshold, tf.int32).numpy() #profile deemed as fake when the threshold is exceeded

end_time = time.time() #time recorded for after making predictions

latency = end_time - start_time #meausirng time taken to run model

print("autoencoder neural network model latency:", latency)

#autoencoder confusion matrix 
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
aenn_confusionMatrix = confusion_matrix(y_test, aenn_predictions) #creating a confusion matrix using profile labels and my autoencoder models predictions
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html
ConfusionMatrixDisplay.from_predictions(y_test, aenn_predictions, display_labels=["real", "fake"])
plt.title("autoencoder neural network model confusion matrix:")
plt.show()
print("autoencoder confusion matrix:", aenn_confusionMatrix)


#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
#printing the accuracy of my autoencoder neural network by the F1 score, recall, and percision 
print("classification report for autoencoder neural network:\n", classification_report(y_test, aenn_predictions))

#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
tn, fp, fn, tp = aenn_confusionMatrix.ravel()
#calculating false positive rate
aenn_fpr = fp / (fp + tn)
print("autoencoder neural network false positive rate:", aenn_fpr)

#trying to find out the size of my autoencoder neural network model 
#adapted from, https://numpy.org/devdocs/reference/generated/numpy.save.html
aenn_model.save("autoencoder_nn_model.keras")
#adapted from https://www.digitalocean.com/community/tutorials/how-to-get-file-size-in-python
file_path = Path('autoencoder_nn_model.keras')
file_size = file_path.stat().st_size
print(f"autoencoder file size: {file_size} bytes")

###############################################
#deep neural network (DNN) model
print("deep neural network (DNN) model:")

#creating my dnn model 
#reference, https://keras.io/guides/sequential_model/
#reference, https://keras.io/api/models/sequential/
#reference, https://keras.io/api/layers/core_layers/dense/
#reference, https://keras.io/api/layers/activations/
dnn_model = keras.Sequential([layers.Input(shape=(12,)), layers.Dense(128, activation="relu"), layers.Dense(64, activation="relu"), layers.Dense(32, activation="relu"), layers.Dense(1, activation="sigmoid")])

dnn_model.summary() #displaying model arch

#compile dnn model 
#adapted from, https://keras.io/api/models/model_training_apis/
dnn_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

#timing how long it takes to train dnn model
#reference, https://realpython.com/python-timer/
start_time = time.time()

#adapted from, https://keras.io/api/models/model_training_apis/
dnn_history = dnn_model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2, verbose=1)

end_time = time.time() #stopping timer measuring training time 

dnn_training_time = end_time - start_time #calculating training time

print("deep neural network model training time: ", dnn_training_time)

#########quantisation##########
#my trained dnn model is being converted to tensorflow lite
#reference, puser_data from moodle module machine learning and ai
converter = tf.lite.TFLiteConverter.from_keras_model(dnn_model)

#reducing my models size (weights) from 32 bit floating point to a 8 bit int
converter.optimizations = [tf.lite.Optimize.OPTIMIZE_FOR_SIZE]
tflite_model = converter.convert() #converting my dnn model
with open("dnn_quant_converted_model.tflite", "wb") as f:
    f.write(tflite_model)

#refernce, https://www.tensorflow.org/api_docs/python/tf/lite/Interpreter?version=stable#get_input_details
#loading my quantinised dnn model 
#need to check if quantisation affected my dnn models accuracy
interpreter = tf.lite.Interpreter("dnn_quant_converted_model.tflite")
interpreter.allocate_tensors() #allocating memory before executing

#getting input and output details from my dnn quantisatised model
output = interpreter.get_output_details()
input = interpreter.get_input_details()
print("output details:", output) #i wanted to see the output and input details
print("input details", input)
#creating test
input_data = tf.constant(X_test[:1], dtype=tf.float32)
interpreter.set_tensor(input[0]['index'], input_data)
interpreter.invoke()
predictions = interpreter.get_tensor(output[0]['index']) #reference, https://medium.com/@abhiiishekyadav/quantization-of-keras-model-with-tensorflow-5cfb0843b33d
print("quantinised dnn model prediction:", predictions)

#testing quantinised model accuracy
#adapted from, https://www.tensorflow.org/model_optimization/guide/quantization/training_example?_gl=1*1b8qp30*_up*MQ..*_ga*MTczNzcyMzU1NC4xNzk1MjY1MjQ1*_ga_W0YLR4190T*czE3OTUyNjUyNDQkbzEkZzAkdDE3OTUyNjUyNDQkajYwJGwwJGgw#train_and_evaluate_the_model_against_baseline
predictions= [] 

for i, test_profile in enumerate(X_test):
    #adding batch dimensions and converting to float32
    test_profile = np.expand_dims(test_profile, axis=0).astype(np.float32)

    #my models input data format
    interpreter.set_tensor(input[0]['index'], test_profile)
    interpreter.invoke() #run inference

    prediction = interpreter.get_tensor(output[0]['index'])
    predictions.append(prediction[0][0])

predictions = np.array(predictions)
print("quantinised DNN model predictions:", len(predictions))

#quantinised dnn confusion matrix
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html

#quantinised dnn confusion matrix
quant_predictions = (predictions >= 0.5).astype(int) #below 0.5 is real(0) and aboce 0.5 is fake(1)
quant_dnn_cm = confusion_matrix(y_test, quant_predictions)
#confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test, quant_predictions, display_labels=["real", "fake"])
plt.title("Quantinised DNN neural network model confusion matrix:")
plt.show()
print("confusion model for my quantinised DNN model:", quant_dnn_cm)

#classification for my quantised dnn model
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
#printing the accuracy of my DNN neural network by the F1 score, recall, and percision 
print("classification report for my quantised deep neural network:\n", classification_report(y_test, quant_predictions))

#creating a float
#reference, https://www.tensorflow.org/model_optimization/guide/quantization/training_example#setup
float_converter = tf.lite.TFLiteConverter.from_keras_model(dnn_model)
float_tflite_model = float_converter.convert()

#creating temp files 
# Measure sizes of models.
_, float_file = tempfile.mkstemp('.tflite')
_, quant_file = tempfile.mkstemp('.tflite')

with open(quant_file, 'wb') as f:
  f.write(tflite_model)

with open(float_file, 'wb') as f:
  f.write(float_tflite_model)

print("Float model in Mb:", os.path.getsize(float_file) / float(2**20))
print("Quantized model in Mb:", os.path.getsize(quant_file) / float(2**20))

#seeing how many times smaller my quantised model is compared to the original dnn model
#reference, https://www.tensorflow.org/tutorials/optimization/compression#regularization_effect_and_size%E2%80%93accuracy_trade-off
print(f"compressed file vs original ratio: {(os.path.getsize(float_file) / os.path.getsize(quant_file)):0.2f}x")

#adapted from, https://keras.io/api/models/model_training_apis/
#adapted from, https://www.tensorflow.org/tutorials/keras/classification
#adapted from, https://keras.io/api/metrics/accuracy_metrics/
#predictions on my dnn model
dnn_probabilities = dnn_model.predict(X_test)

#real 0 and fake 1 prediction conversions
dnn_predictions = (dnn_probabilities >= 0.5).astype(int).ravel()

#dnn confusion matrix
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
dnn_confusionMatrix = confusion_matrix(y_test, dnn_predictions) #creating a confusion matrix using profile labels and my dnn models predictions
#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html
ConfusionMatrixDisplay.from_predictions(y_test, dnn_predictions, display_labels=["real", "fake"])
plt.title("DNN neural network model confusion matrix:")
plt.show()
print("DNN confusion matrix:", dnn_confusionMatrix)

#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
#printing the accuracy of my DNN neural network by the F1 score, recall, and percision 
print("classification report for deep neural network:\n", classification_report(y_test, dnn_predictions))

#adapted from, https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
tn, fp, fn, tp = dnn_confusionMatrix.ravel()
#calculating false positive rate
dnn_fpr = fp / (fp + tn)
print("deep neural network false positive rate:", dnn_fpr)

#trying to find out the size of my deep neural network model 
#adapted from, https://numpy.org/devdocs/reference/generated/numpy.save.html
dnn_model.save("deep_nn_model.keras")
#adapted from https://www.digitalocean.com/community/tutorials/how-to-get-file-size-in-python
file_path = Path('deep_nn_model.keras')
file_size = file_path.stat().st_size
print(f"deep file size: {file_size} bytes")

#measuring latency
#adapted from, https://younsess-elbrag.medium.com/measuring-neural-network-performance-latency-and-throughput-on-gpu-5d54657871f0
#adspted from, https://docs.python.org/3/library/time.html
#reference, https://docs.python.org/3/library/timeit.html
start_time = time.time() #time recording before training model 
dnn_model.predict(X_test, verbose=0)
end_time = time.time()
dnn_latency = end_time - start_time
print("DNN model latency:", dnn_latency) 

