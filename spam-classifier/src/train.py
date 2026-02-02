from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, classification_report


def main():
    project_root = Path(__file__).resolve().parents[1]
    data_path = project_root / "data" / "SMSSpamCollection"
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)

    df = pd.read_csv(data_path, sep="\t", header=None, names=["label", "text"])
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=3000
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, models_dir / "spam_model.joblib")
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.joblib")

    print("\nModelo y vectorizador guardados en /models")


if __name__ == "__main__":
    main()
