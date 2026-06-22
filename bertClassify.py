import pandas as pd
import numpy as np
import torch
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load dataset
file_path = os.path.join("data", "converted_timestamp.csv")
df = pd.read_csv(file_path, encoding='cp1252')

# Optional: sample for faster testing
# df = df.sample(n=1000, random_state=42)

text_column = 'text'
label_column = 'label'

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df[text_column], df[label_column], test_size=0.2, random_state=42
)

# Tokenizer
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
train_encodings = tokenizer(list(X_train), truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(list(X_test), truncation=True, padding=True, max_length=128)

# Dataset class
class StressDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = StressDataset(train_encodings, list(y_train))
test_dataset = StressDataset(test_encodings, list(y_test))

# Load DistilBERT model
model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=2).to(device)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=1,  # faster for debug
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    warmup_steps=10,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    load_best_model_at_end=True,
    fp16=torch.cuda.is_available(),
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Train
trainer.train()

# Evaluate
predictions = trainer.predict(test_dataset)
preds = np.argmax(predictions.predictions, axis=1)

accuracy = accuracy_score(y_test, preds)
print(f"\nAccuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, preds))

# Convert to datetime
df['normal_timestamp'] = pd.to_datetime(df.get('normal_timestamp'), errors='coerce', format='mixed')
df['month'] = df['normal_timestamp'].dt.strftime('%B')
month_order = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']
df['month'] = pd.Categorical(df['month'], categories=month_order, ordered=True)

# Define professions
professions = ['r/Professors', 'r/PhD', 'r/GradSchool', 'r/csMajors', 'r/EngineeringStudents']
df = df[df['tag'].isin(professions)]

# Heatmap data prep
if 'subreddit' in df.columns:
    heatmap_data = df.groupby(['month', 'subreddit']).size().unstack(fill_value=0)

# Line plot per profession
for profession in professions:
    prof_df = df[df['tag'] == profession]
    if 'subreddit' not in prof_df.columns:
        continue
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

# Boxplot: Emotion label distribution
plt.figure(figsize=(14, 6))
sns.boxplot(data=df, x='subreddit', y='label', hue='subreddit')
plt.title('Emotion Label Distribution by Profession')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Boxplot: Confidence score (if available)
if 'confidence' in df.columns:
    for profession in professions:
        subset = df[df['tag'] == profession]
        plt.figure(figsize=(10, 5))
        sns.boxplot(data=subset, x='subreddit', y='confidence', palette='Set2')
        plt.title(f"Emotion Confidence Distribution in {profession}")
        plt.xlabel("Subreddit")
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
