# Week 3 — Amazon Product Review Sentiment Analysis

## Project Overview
This project demonstrates a machine-learning application that classifies product review text as **positive** or **negative**. It cleans review text, converts text into numerical TF-IDF features, splits the dataset into training and testing sets, trains a Scikit-learn Logistic Regression classifier, and evaluates the model using accuracy and F1-score.

## Key Objectives
- Load and clean product review text with Pandas.
- Convert text into numerical features using TF-IDF.
- Split data into training and testing sets.
- Train a classification model using Scikit-learn.
- Predict sentiment for new user-entered reviews.
- Evaluate the model with accuracy and F1-score.

## Tools and Libraries
- Python 3.8+
- Pandas
- NumPy
- Scikit-learn
- Joblib
- VS Code or Google Colab

## Project Structure
```text
Amazon-Product-Review-Sentiment-Analysis/
├── main.py
├── README.md
├── requirements.txt
├── data/
│   └── amazon_reviews_sample.csv
├── outputs/
│   └── (trained model and TF-IDF vectorizer are generated here)
└── screenshots/
    └── (add your program output screenshot here)
```

## Setup and Run
1. Download or clone this repository.
2. Open the project folder in VS Code.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the program:

```bash
python main.py
```

5. Review the printed evaluation metrics, then type a new product review to test the classifier. Type `exit` to stop.

## Machine Learning Workflow
1. **Load data:** Read the CSV file with Pandas.
2. **Clean data:** Remove missing/empty reviews and invalid sentiment labels.
3. **Train/test split:** Keep 80% for training and 20% for testing with stratified sampling.
4. **Text vectorization:** Use `TfidfVectorizer` with unigrams and bigrams.
5. **Model training:** Train a Logistic Regression classifier.
6. **Evaluation:** Display accuracy, F1-score, classification report, and confusion matrix.
7. **Prediction:** Accept a new review and predict positive or negative sentiment.

## Dataset Note — Please Read
The included `amazon_reviews_sample.csv` is a **small synthetic practice dataset created for this learning project**. It is not downloaded from Amazon and does not contain real customer reviews. Use a properly licensed, genuine review dataset if your assignment specifically requires real Amazon customer data. The evaluation scores on this small sample are for demonstrating the workflow only and should not be treated as real-world model performance.

## Outputs
After running the project, the `outputs/` folder contains:
- `sentiment_model.joblib`
- `tfidf_vectorizer.joblib`

## Author
Add your name here before publishing.
