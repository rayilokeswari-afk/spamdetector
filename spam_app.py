# ===========================
# 1️⃣ Import Libraries
# ===========================
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack
import joblib
import streamlit as st

# ===========================
# 2️⃣ Load Dataset
# ===========================
df = pd.read_csv("spam.csv", encoding='latin-1')  # same folder as script
df = df[['v1','v2']]  # select only relevant columns
df.columns = ['Label','Text']  # rename columns

# Map labels to 0 (Not Spam) / 1 (Spam)
df['Label'] = df['Label'].map({'ham':0,'spam':1})

# ===========================
# 3️⃣ Preprocess Text
# ===========================
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'<.*?>','', text)
    text = re.sub(r'[^a-z\s]','', text)
    text = re.sub(r'\s+',' ', text).strip()
    return text

df['Text'] = df['Text'].apply(preprocess_text)

# ===========================
# 4️⃣ Train-Test Split
# ===========================
X_train, X_test, y_train, y_test = train_test_split(
    df['Text'], df['Label'], test_size=0.2, random_state=42
)

# ===========================
# 5️⃣ TF-IDF Vectorization
# ===========================
# Word-level
word_vectorizer = TfidfVectorizer(ngram_range=(1,2), analyzer='word')
X_train_word = word_vectorizer.fit_transform(X_train)
X_test_word = word_vectorizer.transform(X_test)

# Char-level
char_vectorizer = TfidfVectorizer(ngram_range=(2,4), analyzer='char_wb')
X_train_char = char_vectorizer.fit_transform(X_train)
X_test_char = char_vectorizer.transform(X_test)

# Combine features
X_train_vec = hstack([X_train_word, X_train_char])
X_test_vec = hstack([X_test_word, X_test_char])

# ===========================
# 6️⃣ Train Logistic Regression
# ===========================
lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
lr_model.fit(X_train_vec, y_train)

# Evaluate
y_pred = lr_model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ===========================
# 7️⃣ Save Model and Vectorizers
# ===========================
joblib.dump(lr_model, "spam_model.pkl")
joblib.dump(word_vectorizer, "word_vectorizer.pkl")
joblib.dump(char_vectorizer, "char_vectorizer.pkl")
print("✅ Model and vectorizers saved!")

# ===========================
# 8️⃣ Streamlit App
# ===========================
st.title("📧 Spam Email Detector")
st.write("Enter an email message below to check if it is spam or not.")

email_input = st.text_area("Email Content", height=200)

def predict_email(text, threshold=0.5):
    text = preprocess_text(text)
    vec_word = word_vectorizer.transform([text])
    vec_char = char_vectorizer.transform([text])
    vec = hstack([vec_word, vec_char])
    prob = lr_model.predict_proba(vec)[0][1]
    return "Spam" if prob >= threshold else "Not Spam", prob

if st.button("Predict"):
    if email_input.strip() != "":
        prediction, probability = predict_email(email_input)
        st.write(f"**Prediction:** {prediction}")
        st.write(f"**Spam Probability:** {probability:.2f}")
    else:
        st.warning("Please enter an email message!")
