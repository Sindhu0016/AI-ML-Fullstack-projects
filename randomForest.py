import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import re
from nltk.corpus import stopwords
import nltk
import seaborn as sns
import os
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_dir, "data", "converted_timestamp.csv")
df = pd.read_csv(file_path,  encoding='cp1252')


text_column = 'text'
label_column = 'label'

nltk.download('stopwords')


from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
lemmatizer = WordNetLemmatizer()

def preprocess_text_advanced(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    text = customDictionary(text)
    words = text.split()
    words = [lemmatizer.lemmatize(word) for word in words if word not in stopwords.words('english') and len(word) > 2]
    return ' '.join(words)

def customDictionary(text):
    words_to_remove = ['url', 'im', 'hey', 'hi']
    # Create a regex pattern that matches whole words only
    pattern = r'\b(' + '|'.join(map(re.escape, words_to_remove)) + r')\b'
    # Replace them with an empty string
    wantedWords = re.sub(pattern, '', text)
    # Optionally clean up extra spaces
    wantedWords = re.sub(r'\s+', ' ', wantedWords).strip()

    return wantedWords

# Apply preprocessing
def preprocess_text(text):
    text = re.sub(r'http\S+', '', text) 
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = text.lower()
    text = customDictionary(text)
    text = ' '.join(word for word in text.split() if word not in stopwords.words('english'))
    return text

df['cleaned_text'] = df[text_column].apply(preprocess_text_advanced)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df['cleaned_text']).toarray()
y = df[label_column]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42) 

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

# Classification report
print(classification_report(y_test, y_pred))

y_pred = model.predict(X_test)

import matplotlib.pyplot as plt

 
# Convert to datetime safely
df['normal_timestamp'] = pd.to_datetime(df['normal_timestamp'], format='mixed', dayfirst=False, errors='coerce')

# Extract month name
df['month'] = df['normal_timestamp'].dt.strftime('%B')

# Define month order
month_order = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']

# Define professions
professions = ['r/Professors', 'r/PhD', 'r/GradSchool', 'r/csMajors', 'r/EngineeringStudents']

# Filter data
df = df[df['tag'].isin(professions)]

# Order months
df['month'] = pd.Categorical(df['month'], categories=month_order, ordered=True)

# Heatmap data prep: count of posts per month per subreddit
heatmap_data = df.groupby(['month', 'subreddit']).size().unstack(fill_value=0)


# Line plot per profession
for profession in professions:
    prof_df = df[df['tag'] == profession]

    count_df = prof_df.groupby(['month', 'subreddit']).size().reset_index(name='count')
    count_df['month'] = pd.Categorical(count_df['month'], categories=month_order, ordered=True)
    count_df.sort_values('month', inplace=True)

    plt.figure(figsize=(12, 6))
    sns.lineplot(data=count_df, x='month', y='count', hue='subreddit', marker='o')
    plt.title(f'Month-wise Emotion Trends in {profession}')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.legend(title='Tag')
    plt.show()

# Boxplot: Emotion label distribution by subreddit
plt.figure(figsize=(14, 6))
sns.boxplot(data=df, x='subreddit', y='label', hue='subreddit')
plt.title('Emotion Label Distribution by Profession')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Boxplot: Confidence score distribution per profession
for profession in professions:
    plt.figure(figsize=(10, 5))
    subset = df[df['tag'] == profession]

    sns.boxplot(data=subset, x='subreddit', y='confidence', palette='Set2')
    plt.title(f"Emotion Confidence Distribution in {profession}")
    plt.xlabel("Emotion Tag")
    plt.ylabel("Confidence Score")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

df = df[df['tag'].isin(professions)]
# Separate Bar Graph for Each Profession: Monthly Post Counts
for profession in professions:
    prof_df = df[df['tag'] == profession]

    if prof_df.empty:
        print(f"No data for {profession}, skipping.")
        continue

    monthly_counts = prof_df['month'].value_counts().reindex(month_order, fill_value=0)

    plt.figure(figsize=(10, 5))
    monthly_counts.plot(kind='bar', color='skyblue')
    plt.title(f'Month-wise Post Count for {profession}')
    plt.xlabel('Month')
    plt.ylabel('Number of Posts')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
