import streamlit as st
import joblib
import re
import nltk
import shutil
import zipfile

from pathlib import Path
from nltk.corpus import stopwords

# Configure NLTK data directory
NLTK_DATA_DIR = Path("/tmp/nltk_data")
NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)

nltk.data.path.insert(0, str(NLTK_DATA_DIR))


# Load English stopwords safely
def load_stopwords():
    try:
        return set(stopwords.words("english"))

    except LookupError:
        pass

    # Remove potentially corrupted files before retrying
    zip_file = NLTK_DATA_DIR / "corpora" / "stopwords.zip"
    corpus_dir = NLTK_DATA_DIR / "corpora" / "stopwords"

    for attempt in range(2):
        try:
            if attempt == 1:
                shutil.rmtree(corpus_dir, ignore_errors=True)

                if zip_file.exists():
                    zip_file.unlink()

            downloaded = nltk.download(
                "stopwords",
                download_dir=str(NLTK_DATA_DIR),
                quiet=True,
                force=(attempt == 1),
                raise_on_error=True
            )

            if not downloaded:
                raise RuntimeError("NLTK stopwords download failed.")

            return set(stopwords.words("english"))

        except (EOFError, zipfile.BadZipFile, LookupError):
            shutil.rmtree(corpus_dir, ignore_errors=True)

            if zip_file.exists():
                zip_file.unlink()

    raise RuntimeError("Unable to download NLTK stopwords.")


stop_words = load_stopwords()

# Preserve negation words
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
