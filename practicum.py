#list of imports and downloads below.
import pandas as pd
import numpy as np
import re
import string

#refernce for reading in csv code, https://www.geeksforgeeks.org/pandas/reading-csv-files-in-python/
#reference for encoding line, https://docs.python.org/3/library/csv.html
#reading in csv file with user profiles, encoding is latin-1 to avoid errors with special characters
df = pd.read_csv('raw_user_profiles.csv', encoding='latin-1')

print(df)