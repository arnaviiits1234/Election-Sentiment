# Election Outcome Prediction from Voter Sentiment

Predicts election vote shares and win probabilities from social media posts using a TF-IDF + Logistic Regression sentiment model trained on the Stanford Sentiment140 dataset (1.6M tweets).

## Files
- `election_sentiment_prediction.ipynb` — Google Colab notebook (automatically downloads and extracts Sentiment140).
- `election_sentiment_prediction.py` — Standalone Python script.
- `requirements.txt` — Python dependencies.

## Dataset
Stanford Sentiment140 (`training.1600000.processed.noemoticon.csv`):
- Direct archive: https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip

## Quick Start

### Google Colab
1. Upload `election_sentiment_prediction.ipynb` to Google Colab.
2. Run all cells from top to bottom.

### Local Python
```bash
pip install -r requirements.txt
python election_sentiment_prediction.py
```
*(Place `training.1600000.processed.noemoticon.csv` in the same directory before running the script locally.)*
