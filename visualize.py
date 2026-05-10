# visualize.py
# Loads the trained model and vectorizer, then generates and saves three images:
# wordcloud.png, top_words.png, and confusion_matrix.png

import pandas as pd
import pickle
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from wordcloud import WordCloud
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# Load artifacts
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

df = pd.read_csv('dataset_cleaned.csv')
df['cleaned'] = df['cleaned'].fillna('')

# --- 1. Word Cloud of all spam messages ---
spam_text = ' '.join(df[df['label'] == 'spam']['cleaned'])
wc = WordCloud(width=800, height=400, background_color='white').generate(spam_text)
plt.figure(figsize=(10, 5))
plt.imshow(wc, interpolation='bilinear')
plt.axis('off')
plt.title('Spam Word Cloud')
plt.tight_layout()
plt.savefig('wordcloud.png', dpi=150)
plt.close()
print("Saved wordcloud.png")

# --- 2. Top 20 spam-associated words by model weight ---
feature_names = vectorizer.get_feature_names_out()
spam_idx = list(model.classes_).index('spam')
log_probs = model.feature_log_prob_[spam_idx]
top_indices = np.argsort(log_probs)[-20:]
top_words = [feature_names[i] for i in top_indices]
top_scores = [log_probs[i] for i in top_indices]

plt.figure(figsize=(10, 6))
plt.barh(top_words, top_scores, color='tomato')
plt.xlabel('Log Probability')
plt.title('Top 20 Spam-Associated Words')
plt.tight_layout()
plt.savefig('top_words.png', dpi=150)
plt.close()
print("Saved top_words.png")

# --- 3. Confusion Matrix ---
_, X_test, _, y_test = train_test_split(
    df['cleaned'], df['label'], test_size=0.2, random_state=42
)
X_test_vec = vectorizer.transform(X_test)
y_pred = model.predict(X_test_vec)
cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.colorbar(im, ax=ax)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['ham', 'spam']); ax.set_yticklabels(['ham', 'spam'])
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title('Confusion Matrix')
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=14)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("Saved confusion_matrix.png")
