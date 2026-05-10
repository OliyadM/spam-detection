# preprocess.py
# Loads spam.csv, cleans text (lowercase, remove punctuation/numbers, stopwords, stemming),
# and saves the cleaned dataset as dataset_cleaned.csv

import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

df = pd.read_csv('spam.csv', encoding='latin-1')[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})

df['cleaned'] = df['message'].apply(clean_text)

df.to_csv('dataset_cleaned.csv', index=False)

total = len(df)
spam_count = (df['label'] == 'spam').sum()
ham_count = (df['label'] == 'ham').sum()

print(f"Total messages : {total}")
print(f"Spam           : {spam_count}")
print(f"Ham            : {ham_count}")
