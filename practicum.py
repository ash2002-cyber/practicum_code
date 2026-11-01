#list of imports and downloads below.
import pandas as pd
import numpy as np
import re
import string
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt

#refernce for reading in csv code, https://www.geeksforgeeks.org/pandas/reading-csv-files-in-python/
#reference for encoding line, https://docs.python.org/3/library/csv.html
#reading in csv file with user profiles, encoding is latin-1 to avoid errors with special characters
df = pd.read_csv('raw_user_profiles.csv', encoding='latin-1')

print(df)
df.head() #first 5 records from 0-4 and last 5 records
#starting preprocessing and cleaning the dataset
#reference for pre-processing and cleaning the dataset, https://www.geeksforgeeks.org/data-analysis/data-preprocessing-machine-learning-python/
df.duplicated()

df.info() #prints all the columns and lists the number of non-null values
print(df.isnull().sum()) #prints the columns with the count of non-null values

features = ['account_age_days', 'profile_completeness', 'followers_count', 'following_count', 'posts_count', 'is_private', 'is_verified', 'profile_picture', 'profile_banner', 'has_bio', 'has_website', 'has_location']
print(features) #printing the features selected for the dataset

X = df[features] #selecting the features for the dataset

print(X)

#setting the target variable as is_fake 
Y = df['is_fake'].astype(int) #setting the target variable as is_fake and converting it to integer type

print(Y.value_counts()) 
