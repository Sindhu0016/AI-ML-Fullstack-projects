import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import re
from nltk.corpus import stopwords
import nltk
import datetime
import os


def convertSocialStamp():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "data", "dreaddit_StressAnalysis.csv")
    df_b4conversion = pd.read_csv(file_path,  encoding='cp1252')

    timestamp_column = "social_timestamp"  

    df_b4conversion["readable_time"] = pd.to_datetime(df_b4conversion[timestamp_column], unit='s')
    output_file = "data/converted_timestamp.csv"
    df_b4conversion.to_csv(output_file, index=False)

    print(f"File saved as: {output_file}")


convertSocialStamp()
