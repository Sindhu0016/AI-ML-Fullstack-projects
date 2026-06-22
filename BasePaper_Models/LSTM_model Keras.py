import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from keras.preprocessing.text import Tokenizer
from keras.utils import pad_sequences
from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dense, Dropout
import os


# Load dataset
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join( "data", "converted_timestamp.csv")
df = pd.read_csv(file_path, encoding='cp1252')

# Download stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Preprocess text
def preprocess_text(text):
    text = re.sub(r'http\S+', '', str(text))
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    text = text.lower()
    return ' '.join(word for word in text.split() if word not in stop_words)

df['cleaned_text'] = df['text'].apply(preprocess_text)

# Tokenization and padding
max_words = 5000
max_len = 100

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(df['cleaned_text'])

X = tokenizer.texts_to_sequences(df['cleaned_text'])
X = pad_sequences(X, maxlen=max_len)
y = df['label'].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)

# Build LSTM model
model = Sequential()
model.add(Embedding(input_dim=max_words, output_dim=64, input_length=max_len))
model.add(LSTM(64, return_sequences=False))
model.add(Dropout(0.5))
model.add(Dense(1, activation='sigmoid'))  # Binary classification

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1)

# Evaluate
y_pred_probs = model.predict(X_test)
y_pred = (y_pred_probs > 0.5).astype(int)

# Metrics
accuracy = accuracy_score(y_test, y_pred)
print(f"Validation Accuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, y_pred))


# Optional: Month and profession-based analysis
if 'normal_timestamp' in df.columns:
    df['normal_timestamp'] = pd.to_datetime(df['normal_timestamp'], format='mixed', dayfirst=False, errors='coerce')
    df['month'] = df['normal_timestamp'].dt.strftime('%B')

    month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                   'July', 'August', 'September', 'October', 'November', 'December']
    df['month'] = pd.Categorical(df['month'], categories=month_order, ordered=True)
else:
    print("Column 'normal_timestamp' not found. Skipping time-based plots.")
    df['month'] = None

# Profession-based analysis
professions = ['r/Professors', 'r/PhD', 'r/GradSchool', 'r/csMajors', 'r/EngineeringStudents']
df = df[df['tag'].isin(professions)]

# Monthly post trend per profession
if df['month'].notna().any():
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
        plt.legend(title='Subreddit')
        plt.show()
else:
    print("Month data unavailable or incomplete. Skipping line plots.")

# Boxplot: Label distribution
plt.figure(figsize=(14, 6))
sns.boxplot(data=df, x='subreddit', y='label', hue='subreddit')
plt.title('Emotion Label Distribution by Profession')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Boxplot: Confidence score distribution
if 'confidence' in df.columns:
    for profession in professions:
        subset = df[df['tag'] == profession]

        plt.figure(figsize=(10, 5))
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