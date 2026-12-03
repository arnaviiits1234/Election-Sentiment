import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from scipy.special import softmax

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_post(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def load_sentiment140(csv_path: str, sample_frac: float = 1.0) -> pd.DataFrame:
    cols = ["target", "ids", "date", "flag", "user", "text"]
    df = pd.read_csv(
        csv_path,
        encoding="latin-1",
        names=cols,
        usecols=["target", "text"],
    )
    df = df[df["target"].isin([0, 4])].copy()
    df["label"] = (df["target"] == 4).astype(int)

    if sample_frac < 1.0:
        df = df.sample(frac=sample_frac, random_state=42)

    df["clean_text"] = df["text"].map(clean_post)
    df = df[df["clean_text"].str.len() > 0]
    return df[["clean_text", "label"]]


def train_sentiment_model(df: pd.DataFrame):
    X_train, X_val, y_train, y_val = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.1,
        stratify=df["label"],
        random_state=42,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=250_000,
        min_df=3,
        sublinear_tf=True,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)

    clf = LogisticRegression(C=2.0, max_iter=1000, n_jobs=-1)
    clf.fit(X_train_vec, y_train)

    val_preds = clf.predict(X_val_vec)
    print(f"Validation Accuracy: {accuracy_score(y_val, val_preds):.4f}")
    print(classification_report(y_val, val_preds, target_names=["Negative", "Positive"]))
    return vectorizer, clf


def score_voter_posts(
    posts_df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    clf: LogisticRegression,
    candidates: dict[str, list[str]],
) -> pd.DataFrame:
    scored = posts_df.copy()
    scored["clean_text"] = scored["text"].map(clean_post)
    scored = scored[scored["clean_text"].str.len() > 0].copy()

    probs = clf.predict_proba(vectorizer.transform(scored["clean_text"]))
    scored["p_neg"] = probs[:, 0]
    scored["p_pos"] = probs[:, 1]
    scored["net_sentiment"] = scored["p_pos"] - scored["p_neg"]

    rows = []
    for cand, terms in candidates.items():
        pattern = re.compile("|".join(re.escape(t.lower()) for t in terms))
        matched = scored[scored["clean_text"].str.contains(pattern, regex=True)]

        n_posts = len(matched)
        mean_net = matched["net_sentiment"].mean() if n_posts > 0 else 0.0
        pos_rate = matched["p_pos"].mean() if n_posts > 0 else 0.5

        rows.append(
            {
                "candidate": cand,
                "post_count": n_posts,
                "positive_share": pos_rate,
                "mean_net_sentiment": mean_net,
            }
        )

    return pd.DataFrame(rows)


def predict_election_outcome(
    summary_df: pd.DataFrame,
    temperature: float = 2.5,
    historical_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    out = summary_df.copy()

    if historical_df is not None and len(historical_df) >= 3:
        x = historical_df["mean_net_sentiment"].to_numpy()
        y = historical_df["actual_vote_share"].to_numpy()
        slope, intercept = np.polyfit(x, y, deg=1)
        raw_share = np.clip(intercept + slope * out["mean_net_sentiment"], 0.01, 0.99)
        out["predicted_vote_share"] = raw_share / raw_share.sum()
    else:
        logits = temperature * out["mean_net_sentiment"].to_numpy()
        out["predicted_vote_share"] = softmax(logits)

    share_logits = 12.0 * out["predicted_vote_share"].to_numpy()
    out["estimated_win_prob"] = softmax(share_logits)
    return out.reset_index(drop=True)


if __name__ == "__main__":
    SENTIMENT140_PATH = "training.1600000.processed.noemoticon.csv"

    s140_df = load_sentiment140(SENTIMENT140_PATH, sample_frac=1.0)
    vectorizer, clf = train_sentiment_model(s140_df)

    voter_posts = pd.DataFrame(
        {
            "text": [
                "Candidate Rivera's jobs plan actually makes sense for small businesses #Election",
                "Really disappointed with Rivera's latest speech on healthcare costs.",
                "Vance has strong momentum in the suburbs after last night's debate!",
                "Another vague promise from Vance with zero real policy details.",
                "Excited to vote early for Rivera this weekend!",
                "Not buying Vance's economic numbers at all.",
            ]
        }
    )

    candidates = {
        "Rivera": ["rivera", "@rivera"],
        "Vance": ["vance", "@vance"],
    }

    sentiment_summary = score_voter_posts(voter_posts, vectorizer, clf, candidates)
    forecast = predict_election_outcome(sentiment_summary)

    print("\nCandidate Sentiment & Forecast:")
    print(forecast.to_string(index=False))
