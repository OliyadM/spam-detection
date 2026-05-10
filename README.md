# SMS Spam Detector

A machine learning web app that classifies SMS messages as spam or ham using Naive Bayes and TF-IDF. Built with Python and Streamlit.

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/your-username/spam-detector.git
cd spam-detector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download `spam.csv` from Kaggle:
👉 https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

Place the file in the root of the project folder.

### 4. Run in order

```bash
python preprocess.py
```
Cleans the data and saves `dataset_cleaned.csv`.

```bash
python train.py
```
Trains the model and saves `model.pkl` and `tfidf.pkl`.

```bash
python visualize.py
```
Generates `wordcloud.png`, `top_words.png`, and `confusion_matrix.png`.

```bash
streamlit run app.py
```
Opens the web app at `http://localhost:8501`.

## Project Structure

```
spam-detector/
├── preprocess.py       # Data cleaning
├── train.py            # Model training
├── visualize.py        # Generate charts
├── app.py              # Streamlit web app
├── requirements.txt
└── README.md
```

## Notes
- `spam.csv` is not included due to Kaggle's terms of service — download it manually (step 3).
- `model.pkl`, `tfidf.pkl`, `*.png`, and `dataset_cleaned.csv` are generated locally and not tracked in git.
