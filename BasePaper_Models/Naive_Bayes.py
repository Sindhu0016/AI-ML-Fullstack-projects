import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Your plotting code
plt.savefig("static/naive_bayes_line.png")
plt.savefig("static/naive_bayes_box.png")
plt.savefig("static/naive_bayes_bar.png")
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join( "data", "converted_timestamp.csv")
df = pd.read_csv(file_path)

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = text.lower()
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

df['cleaned_text'] = df['text'].apply(preprocess_text)

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned_text']).toarray()
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred))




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

# Bar Graphs: Monthly post counts per profession
for profession in professions:
    prof_df = df[df['tag'] == profession]
    if prof_df.empty:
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