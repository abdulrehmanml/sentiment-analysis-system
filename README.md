# 3-class sentiment classification: Positive / Neutral / Negative for social-media text

An end-to-end **Natural Language Processing and Machine Learning system** for classifying social-media text into **Positive, Neutral, and Negative** sentiment.

The project covers the complete workflow from **data cleaning and exploratory analysis to NLP preprocessing, TF-IDF feature extraction, model comparison, external validation, LLM-assisted qualitative analysis, model serialization, and Streamlit deployment**.

**Live Demo:** [Open Sentiment Analysis App](https://sentiment-analysis-system-nlp.streamlit.app/)

**GitHub Repository:** [View Repository](https://github.com/abdulrehmanml/sentiment-analysis-system)

---

## Project Overview

Social-media text is often short, noisy, and inconsistent. It can contain URLs, mentions, hashtags, repeated characters, informal expressions, and ambiguous language.

This project builds a complete sentiment-classification pipeline that transforms this raw text into meaningful machine-learning predictions.

The final selected model is **Logistic Regression with TF-IDF features**, achieving **84.18% accuracy** and a **0.84 macro F1-score** on the evaluation data.

---

## Objectives

* Build a complete 3-class sentiment classification system.
* Clean and normalize noisy social-media text.
* Analyze sentiment and linguistic patterns through EDA.
* Convert text into numerical features using TF-IDF.
* Compare Logistic Regression and Multinomial Naive Bayes.
* Evaluate the selected model on unseen external data.
* Use an LLM for additional qualitative validation.
* Deploy the final model as an interactive Streamlit application.

---

## Project Workflow

```text
Raw Social-Media Dataset
          ↓
Data Inspection
          ↓
Remove Irrelevant Class
          ↓
Missing-Value Handling
          ↓
Duplicate & Conflict Analysis
          ↓
Text Cleaning & Normalization
          ↓
Exploratory Data Analysis
          ↓
Train / Validation Split
          ↓
TF-IDF Feature Extraction
          ↓
Model Training
     ┌───────────────────────┐
     │ Logistic Regression   │
     │ Multinomial Naive Bayes│
     └───────────────────────┘
          ↓
Model Evaluation
          ↓
Model Selection
          ↓
External Validation
          ↓
LLM-Assisted Qualitative Validation
          ↓
Model Serialization
          ↓
Streamlit Deployment
```

---

## Dataset

The dataset contains four main fields:

| Column      | Description                |
| ----------- | -------------------------- |
| `ID`        | Record identifier          |
| `Entity`    | Related entity or topic    |
| `Sentiment` | Sentiment label            |
| `Tweet`     | Original social-media text |

The original dataset contained four classes:

* Positive
* Neutral
* Negative
* Irrelevant

The **Irrelevant** class was removed to focus on the intended 3-class classification problem.

### Final Dataset

After the complete preprocessing and cleaning pipeline:

| Sentiment |    Samples |
| --------- | ---------: |
| Negative  |     19,021 |
| Positive  |     16,466 |
| Neutral   |     15,615 |
| **Total** | **51,102** |

The final dataset contains **no duplicate rows** and **no duplicate cleaned-text entries**.

---

## Data Cleaning & NLP Preprocessing

The preprocessing pipeline was designed specifically for noisy social-media text.

### Cleaning steps

* Removed the `Irrelevant` class.
* Removed missing tweets.
* Removed exact duplicate rows.
* Removed empty texts generated after preprocessing.
* Identified and removed conflicting sentiment labels.
* Removed duplicate cleaned texts.
* Converted text to lowercase.
* Removed URLs.
* Removed user mentions.
* Removed hashtags.
* Removed non-alphabetic characters.
* Reduced excessive repeated characters.
* Removed English stopwords.
* Preserved important negation words such as `no`, `not`, `nor`, and `never`.

The original text was retained in the `Tweet` column, while the processed text was stored in `Clean_Text`.

---

## Exploratory Data Analysis

EDA was used to understand the dataset distribution, tweet length, and common vocabulary.

### Sentiment Distribution

The final dataset is reasonably balanced across the three sentiment classes.

![Sentiment Distribution](images/sentiment_distribution.png)

### Tweet Length Distribution

Most cleaned tweets contain approximately **5–20 words**, while longer tweets occur less frequently.

![Tweet Length Distribution](images/tweet_length.png)

### Overall Frequent Words

Common vocabulary across the dataset includes terms such as `game`, `not`, `im`, `like`, `get`, and `play`.

![Overall Frequent Words](images/frequent_words.png)

---

## Feature Engineering

### TF-IDF Vectorization

The cleaned text was converted into numerical features using **Term Frequency-Inverse Document Frequency (TF-IDF)**.

```python
TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)
```

The configuration captures:

* **Unigrams** — individual words
* **Bigrams** — two-word combinations

The vectorizer was fitted **only on the training data** and then used with `transform()` on validation and external data. This prevents information leakage.

### Feature Matrix

```text
Training:   40,881 × 5,000
Validation: 10,221 × 5,000
```

---

## Machine Learning Models

Two traditional machine-learning algorithms were trained and compared.

### Logistic Regression

Logistic Regression was used as the primary linear classifier for the high-dimensional sparse TF-IDF representation.

```python
LogisticRegression(max_iter=1000)
```

### Multinomial Naive Bayes

Multinomial Naive Bayes was used as a lightweight text-classification baseline.

```python
MultinomialNB()
```

---

## Model Evaluation

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

### Model Comparison

| Model                   |   Accuracy | Macro F1 |
| ----------------------- | ---------: | -------: |
| **Logistic Regression** | **84.18%** | **0.84** |
| Multinomial Naive Bayes |     75.00% |     0.75 |

![Model Comparison](images/model_comparison.png)

Logistic Regression demonstrated stronger overall performance and was selected as the final model.

### Logistic Regression Performance

| Class    | Precision | Recall | F1-score |
| -------- | --------: | -----: | -------: |
| Negative |      0.82 |   0.89 |     0.85 |
| Neutral  |      0.86 |   0.78 |     0.82 |
| Positive |      0.85 |   0.86 |     0.85 |

The **Neutral** class has the lowest recall, indicating that neutral expressions are comparatively more difficult for the model to distinguish from positive and negative sentiment.

### Confusion Matrix

![Logistic Regression Confusion Matrix](images/logistic_regression_confusion_matrix.png)

A separate confusion matrix was also generated for Multinomial Naive Bayes:

![Naive Bayes Confusion Matrix](images/naive_bayes_confusion_matrix.png)

---

## External Validation

After model comparison, Logistic Regression was evaluated on a **separate validation dataset**.

The external dataset was processed using the same preprocessing function, while the previously fitted TF-IDF vectorizer was reused rather than refitted.

### Result

**External validation accuracy: 84.18%**

The similar result provides useful evidence that the selected model performs consistently on previously unseen data from the same general domain.

---

## LLM-Assisted Qualitative Validation

An LLM was integrated through the **Groq API** as an additional qualitative-analysis layer.

Selected predictions from the external validation dataset were reviewed to determine whether the machine-learning predictions appeared reasonable.

For 10 selected examples:

* **6** were judged reasonable/correct.
* **4** were judged questionable/incorrect.

This analysis was intentionally treated as **qualitative validation and error analysis**, not as a formal accuracy metric. The LLM was not used as ground truth and does not replace the supervised evaluation performed using labeled data.

---

## Deployment

The final Logistic Regression model and fitted TF-IDF vectorizer were serialized using Joblib:

```text
sentiment_model.pkl
tfidf_vectorizer.pkl
```

They were then integrated into an interactive **Streamlit application**.

### Application Flow

```text
User Input
    ↓
Text Preprocessing
    ↓
Saved TF-IDF Vectorizer
    ↓
Logistic Regression Model
    ↓
Sentiment Prediction
```

The deployed application allows users to enter a sentence or social-media message and receive a real-time sentiment prediction.

### Streamlit Application

**[Open Live Application](https://sentiment-analysis-system-nlp.streamlit.app/)**

[![Streamlit Application](images/sentiment_analysis_app.png)](https://sentiment-analysis-system-nlp.streamlit.app/)

The deployed prediction uses the saved local machine-learning model and **does not require the Groq API**.

---

## Project Structure

```text
sentiment-analysis-system/
│
├── app.py
├── sentiment_analysis_system.ipynb
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── requirements.txt
├── README.md
├── .gitignore
│
└── images/
    ├── frequent_words.png
    ├── logistic_regression_confusion_matrix.png
    ├── model_comparison.png
    ├── naive_bayes_confusion_matrix.png
    ├── negative_sentiment.png
    ├── neutral_sentiment.png
    ├── positive_sentiment.png
    ├── sentiment_analysis_app.png
    ├── sentiment_distribution.png
    └── tweet_length.png
```

---

## Technologies Used

| Category            | Technologies              |
| ------------------- | ------------------------- |
| Programming         | Python                    |
| Data Processing     | Pandas, NumPy             |
| NLP                 | NLTK                      |
| Visualization       | Matplotlib, Seaborn       |
| Feature Engineering | TF-IDF                    |
| Machine Learning    | Scikit-learn              |
| Model Persistence   | Joblib                    |
| LLM Integration     | Groq API                  |
| Deployment          | Streamlit                 |
| Development         | Jupyter Notebook, VS Code |

---

## Installation & Usage

### Clone the Repository

```bash
git clone https://github.com/abdulrehmanml/sentiment-analysis-system.git
```
```bash
cd sentiment-analysis-system
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## API Key Security

The Groq API is used **only for the notebook's optional LLM-assisted qualitative validation**.

The public Streamlit prediction system does not require the Groq API.

The API key must never be committed to GitHub. Keep it in a local configuration file or environment variable and exclude sensitive files through `.gitignore`.

For example:

```text
config.py
```

---

## Limitations

* Social-media text contains slang, abbreviations, and ambiguous expressions.
* TF-IDF-based models have limited contextual understanding compared with modern transformer models.
* Removing URLs, mentions, hashtags, and punctuation can sometimes remove useful contextual information.
* Some cleaned texts can lose meaning when contractions are normalized.
* LLM-assisted validation is subjective and should not be interpreted as formal ground truth.
* The model is primarily designed for English social-media text within the target dataset domain.
* Performance may vary on significantly different domains or datasets.

---

## Future Improvements

Potential improvements include:

* Hyperparameter tuning.
* Comparison with Linear SVM.
* Character-level TF-IDF features.
* Improved contraction and slang handling.
* Confidence scores in the Streamlit application.
* More systematic error analysis.
* Evaluation on additional external datasets.
* Comparison with transformer-based models such as BERT.

---

## Key Results

| Metric                       | Result                  |
| ---------------------------- | ----------------------- |
| Final Dataset                | **51,102 samples**      |
| Classification Classes       | **3**                   |
| TF-IDF Features              | **5,000**               |
| Best Model                   | **Logistic Regression** |
| Evaluation Accuracy          | **84.18%**              |
| Macro F1                     | **0.84**                |
| External Validation Accuracy | **84.18%**              |
| Deployment                   | **Streamlit**           |
| LLM Integration              | **Groq API**            |

---

## Conclusion

This project demonstrates that a carefully designed traditional NLP pipeline can achieve strong sentiment-classification performance on social-media text without relying on transformer-based models.

The combination of **data cleaning, exploratory analysis, TF-IDF feature engineering, model comparison, external validation, qualitative LLM analysis, and Streamlit deployment** turns the project into a complete machine-learning system rather than a model-training notebook alone.

It demonstrates practical skills across **Data Science, NLP, Machine Learning, Data Visualization, Feature Engineering, Model Evaluation, LLM Integration, and Deployment**.

---

## Author

**Abdul Rehman**

**Focus:** Data Science · NLP · Machine Learning · Python

**GitHub:** [View Profile](https://github.com/abdulrehmanml)

**LinkedIn:** [Connect with me](https://www.linkedin.com/in/abdul-rehmanmughal)
