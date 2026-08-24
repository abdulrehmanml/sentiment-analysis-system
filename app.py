import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords

# Download NLTK stopwords if not already available
nltk.download("stopwords", quiet=True)

# Load English stopwords
stop_words = set(stopwords.words("english"))
stop_words -= {"no", "not", "nor", "never"}

# Load model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words).strip()


# Streamlit configuration
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Sentiment Analysis App")
st.write("Enter a sentence to predict its sentiment.")

user_input = st.text_area("Enter your text here:")

if st.button("Analyze Sentiment"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        cleaned_input = clean_text(user_input)

        if not cleaned_input:
            st.warning("The entered text contains no usable words.")
        else:
            text_vector = vectorizer.transform([cleaned_input])
            prediction = model.predict(text_vector)[0]

            st.subheader("Prediction")
            st.success(f"Sentiment: **{prediction}**")