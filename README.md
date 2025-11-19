# Tweet Sentiment Analysis

A machine learning project that performs sentiment analysis on tweets using Natural Language Processing (NLP) techniques. The project achieves high accuracy using Logistic Regression and Random Forest classifiers with TF-IDF vectorization.

## 📊 Project Overview

This project analyzes Twitter entity sentiment from tweets, classifying them into different sentiment categories (Positive, Negative, Neutral, Irrelevant). The implementation includes comprehensive text preprocessing and compares multiple machine learning models.

## 🎯 Features

- **Text Preprocessing Pipeline**:
  - Lowercase conversion
  - Emoji handling and conversion to text descriptions
  - Punctuation removal
  - Stop words removal
  - Lemmatization with POS tagging
  
- **Machine Learning Models**:
  - Logistic Regression
  - Random Forest Classifier
  
- **Feature Extraction**:
  - TF-IDF vectorization with bigrams
  - 17,000 maximum features

## 📁 Dataset

The project uses the [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis/data) dataset from Kaggle.

- **Training Data**: ~74,682 tweets (`twitter_training.csv`)
- **Validation Data**: ~1,758 tweets (`twitter_validation.csv`)

### Dataset Structure
Each record contains:
- Tweet ID
- Entity/Topic
- Sentiment label (Positive, Negative, Neutral, Irrelevant)
- Tweet text

## 🛠️ Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Required Libraries

```bash
pip install pandas numpy scikit-learn nltk emoji
```

### NLTK Data Downloads

After installing the libraries, download the required NLTK data:

```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('omw-1.4')
```

## 🚀 Usage

### 1. Running the Jupyter Notebook

Open and run the notebook sequentially:

```bash
jupyter notebook sentiment-analysis-using-ml-with-97.ipynb
```

### 2. Training the Models

The notebook automatically:
1. Loads and preprocesses the training data
2. Applies text cleaning and lemmatization
3. Vectorizes text using TF-IDF
4. Trains both Logistic Regression and Random Forest models
5. Evaluates model performance on validation data

### 3. Making Predictions

```python
# Example prediction
txt = "Excited about the new movie release this weekend! Can't wait to watch it 🎬✨"
data = preprocess_text(txt)
data = tfidf.transform([data])

# Using Logistic Regression
prediction_lr = model.predict(data)

# Using Random Forest
prediction_rf = rf_model.predict(data)
```

## 📈 Model Performance

The models are evaluated using:
- Accuracy Score
- Classification Report (Precision, Recall, F1-Score)

Both models achieve competitive performance on the validation dataset.

## 🔧 Text Preprocessing Pipeline

The `preprocess_text()` function performs the following steps:

1. **Lowercase Conversion**: Standardizes text casing
2. **Emoji Handling**: Converts emojis to text descriptions using `emoji.demojize()`
3. **Punctuation Removal**: Removes all punctuation marks
4. **Stop Words Removal**: Filters out common English stop words
5. **Lemmatization**: Reduces words to their base form using POS-aware lemmatization

## 📊 Feature Engineering

- **TF-IDF Vectorization**:
  - Maximum features: 17,000
  - N-gram range: (1, 2) - includes unigrams and bigrams
  - Captures word importance across the corpus

## 🤖 Models

### 1. Logistic Regression
- Max iterations: 1,000
- Multi-class classification
- Fast training and inference

### 2. Random Forest Classifier
- Number of estimators: 100
- Random state: 42 (for reproducibility)
- Ensemble learning approach

## 📝 Project Structure

```
Tweet-Sentiment-Analysis/
│
├── sentiment-analysis-using-ml-with-97.ipynb  # Main notebook
├── twitter_training.csv                        # Training dataset
├── twitter_validation.csv                      # Validation dataset
├── test_tweets.csv                             # Additional test data
├── train_tweet.csv                             # Additional training data
├── en.txt                                      # Language file
├── hi.txt                                      # Language file
└── README.md                                   # This file
```

## 🔍 Key Insights

- Comprehensive text preprocessing significantly improves model performance
- TF-IDF with bigrams captures contextual information effectively
- Both Logistic Regression and Random Forest perform well on tweet sentiment classification
- Emoji handling is crucial for social media text analysis

## 🚧 Future Improvements

- [ ] Implement deep learning models (LSTM, BERT)
- [ ] Add hyperparameter tuning
- [ ] Include cross-validation
- [ ] Expand to multi-lingual sentiment analysis
- [ ] Deploy as a web API
- [ ] Add real-time tweet streaming analysis

## 📚 Dependencies

```
pandas
numpy
scikit-learn
nltk
emoji
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

**lucifer4330k**

## 🙏 Acknowledgments

- Dataset: [Kaggle - Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis/data)
- NLTK library for NLP tools
- scikit-learn for machine learning algorithms

## 📧 Contact

For questions or feedback, please open an issue in the repository.

---

⭐ If you find this project helpful, please give it a star!
