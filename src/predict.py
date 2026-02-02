import sys
from pathlib import Path
import joblib


def main():
    project_root = Path(__file__).resolve().parents[1]

    model_path = project_root / "models" / "spam_model.joblib"
    vect_path = project_root / "models" / "tfidf_vectorizer.joblib"

    if not model_path.exists() or not vect_path.exists():
        print("No encuentro el modelo o el vectorizador. Primero corré: python src\\train.py")
        sys.exit(1)

    model = joblib.load(model_path)
    vectorizer = joblib.load(vect_path)

    if len(sys.argv) > 1:
        text = " ".join(sys.argv[1:]).strip()
    else:
        text = input("Pegá un mensaje: ").strip()

    if not text:
        print("No ingresaste texto.")
        sys.exit(1)

    X = vectorizer.transform([text])

    pred = model.predict(X)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        probs = dict(zip(model.classes_, proba))

        print("\n--- Resultado ---")
        print(f"Texto: {text}")
        print(f"Predicción: {pred.upper()}")
        print(f"P(spam) = {probs.get('spam', 0.0):.3f}")
        print(f"P(ham)  = {probs.get('ham', 0.0):.3f}")
    else:
        print(f"\nPredicción: {pred.upper()}")


if __name__ == "__main__":
    main()
