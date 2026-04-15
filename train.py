"""
PolicyBot AI – ML Training Pipeline
Builds a TF-IDF + cosine similarity retrieval model with intent classification.
Also includes an MLOps update mechanism for continuous retraining.
"""

import os
import json
import pickle
import logging
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.FileHandler("training.log"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

MODEL_DIR = "models"
DATA_DIR  = "data/raw"
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────
#  Intent Training Data
# ─────────────────────────────────────────────
INTENT_DATASET = [
    # scheme_search
    ("tell me about pm kisan", "scheme_search"),
    ("what is ayushman bharat", "scheme_search"),
    ("mudra loan details", "scheme_search"),
    ("schemes for farmers", "scheme_search"),
    ("government schemes for women", "scheme_search"),
    ("housing scheme for poor", "scheme_search"),
    ("skill development programmes", "scheme_search"),
    ("pension scheme details", "scheme_search"),
    ("ujjwala yojana information", "scheme_search"),
    ("jan dhan yojana benefits", "scheme_search"),
    ("list all education schemes", "scheme_search"),
    ("schemes for entrepreneurs", "scheme_search"),
    ("health insurance scheme government", "scheme_search"),
    ("free LPG connection scheme", "scheme_search"),
    ("girl child savings scheme", "scheme_search"),

    # eligibility
    ("am I eligible for pm kisan", "eligibility"),
    ("who can apply for ayushman bharat", "eligibility"),
    ("eligibility criteria for mudra loan", "eligibility"),
    ("who qualifies for ujjwala yojana", "eligibility"),
    ("can I get pmay housing scheme", "eligibility"),
    ("eligibility for sukanya samriddhi", "eligibility"),
    ("age limit for nps", "eligibility"),
    ("income limit for pm kisan", "eligibility"),
    ("who can open jan dhan account", "eligibility"),
    ("qualification for pmkvy training", "eligibility"),

    # benefits
    ("how much money in pm kisan", "benefits"),
    ("what benefits does ayushman give", "benefits"),
    ("mudra loan amount", "benefits"),
    ("how much house allowance pmay", "benefits"),
    ("interest rate sukanya samriddhi", "benefits"),
    ("what does ujjwala provide", "benefits"),
    ("nps tax benefit section", "benefits"),
    ("pmkvy reward amount", "benefits"),
    ("accident insurance jan dhan", "benefits"),

    # application
    ("how to apply pm kisan", "application"),
    ("apply for ayushman bharat card", "application"),
    ("mudra loan application process", "application"),
    ("register for pmkvy training", "application"),
    ("open sukanya samriddhi account", "application"),
    ("pmay application steps", "application"),
    ("how to open nps account", "application"),
    ("apply ujjwala yojana online", "application"),
    ("jan dhan account opening process", "application"),

    # documents
    ("documents needed for pm kisan", "documents"),
    ("papers required for ayushman card", "documents"),
    ("documents for mudra loan", "documents"),
    ("what documents for pmkvy", "documents"),
    ("id proof for jan dhan account", "documents"),
    ("documents for sukanya samriddhi", "documents"),
    ("papers needed for nps account", "documents"),
    ("documents ujjwala yojana", "documents"),

    # greeting
    ("hello", "greeting"),
    ("hi there", "greeting"),
    ("good morning", "greeting"),
    ("namaste", "greeting"),
    ("hey bot", "greeting"),
    ("start", "greeting"),
    ("help me", "greeting"),

    # farewell
    ("bye", "farewell"),
    ("goodbye", "farewell"),
    ("thank you", "farewell"),
    ("thanks", "farewell"),
    ("that's all", "farewell"),
]


# ─────────────────────────────────────────────
#  Text Preprocessing
# ─────────────────────────────────────────────
def build_scheme_corpus(schemes: list[dict]) -> list[str]:
    """Concatenate all textual fields of a scheme into a single document."""
    docs = []
    for s in schemes:
        parts = [
            s.get("title", ""),
            s.get("description", ""),
            s.get("ministry", ""),
            s.get("eligibility", ""),
            s.get("benefits", ""),
            s.get("application_process", ""),
            " ".join(s.get("tags", [])),
            s.get("category", ""),
        ]
        docs.append(" ".join(p for p in parts if p).lower())
    return docs


# ─────────────────────────────────────────────
#  Retrieval Model
# ─────────────────────────────────────────────
class SchemeRetriever:
    """TF-IDF + cosine similarity retrieval engine."""

    def __init__(self, ngram_range=(1, 2), max_features=10_000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            max_features=max_features,
            stop_words="english",
            sublinear_tf=True,
        )
        self.scheme_matrix = None
        self.schemes = []

    def fit(self, schemes: list[dict]):
        self.schemes = schemes
        corpus = build_scheme_corpus(schemes)
        self.scheme_matrix = self.vectorizer.fit_transform(corpus)
        logger.info("Retriever fitted on %d schemes (vocab=%d).",
                    len(schemes), len(self.vectorizer.vocabulary_))

    def query(self, text: str, top_k: int = 3, threshold: float = 0.05):
        vec = self.vectorizer.transform([text.lower()])
        sims = cosine_similarity(vec, self.scheme_matrix).flatten()
        ranked = np.argsort(sims)[::-1]
        results = []
        for idx in ranked[:top_k]:
            if sims[idx] >= threshold:
                results.append({**self.schemes[idx], "score": float(sims[idx])})
        return results

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Retriever saved → %s", path)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────
#  Intent Classifier
# ─────────────────────────────────────────────
class IntentClassifier:
    """Multinomial Naive Bayes intent classifier."""

    LABEL_DESCRIPTIONS = {
        "scheme_search":  "Finding relevant government schemes",
        "eligibility":    "Checking eligibility for a scheme",
        "benefits":       "Understanding benefits of a scheme",
        "application":    "Learning how to apply",
        "documents":      "Knowing required documents",
        "greeting":       "Greeting the bot",
        "farewell":       "Saying goodbye",
    }

    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("clf",   MultinomialNB(alpha=0.1)),
        ])
        self.le = LabelEncoder()

    def fit(self, dataset=None):
        if dataset is None:
            dataset = INTENT_DATASET
        texts, labels = zip(*dataset)
        y = self.le.fit_transform(labels)
        X_tr, X_te, y_tr, y_te = train_test_split(
            texts, y, test_size=0.2, random_state=42, stratify=y
        )
        self.pipeline.fit(X_tr, y_tr)
        y_pred = self.pipeline.predict(X_te)
        report = classification_report(
            y_te, y_pred,
            target_names=self.le.classes_,
            zero_division=0,
        )
        logger.info("Intent classifier trained.\n%s", report)
        return report

    def predict(self, text: str) -> tuple[str, float]:
        probs = self.pipeline.predict_proba([text])[0]
        best  = np.argmax(probs)
        label = self.le.inverse_transform([best])[0]
        return label, float(probs[best])

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("Intent classifier saved → %s", path)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────
#  Response Generator
# ─────────────────────────────────────────────
class ResponseGenerator:
    """Rule-based response composer using retrieved scheme data."""

    GREETING_MSG = (
        "👋 Namaste! I'm **PolicyBot AI** – your guide to Indian government schemes.\n\n"
        "You can ask me things like:\n"
        "• *Tell me about PM-KISAN*\n"
        "• *Schemes for women entrepreneurs*\n"
        "• *How to apply for Ayushman Bharat?*\n"
        "• *What documents do I need for Mudra Loan?*\n\n"
        "How can I help you today?"
    )

    FAREWELL_MSG = (
        "Thank you for using PolicyBot AI! 🇮🇳\n"
        "Remember, you can always visit **myscheme.gov.in** for the full scheme directory. "
        "Have a great day!"
    )

    NO_RESULT_MSG = (
        "I couldn't find a scheme matching your query. Try being more specific, "
        "or visit **myscheme.gov.in** to browse all schemes."
    )

    def scheme_card(self, scheme: dict, intent: str) -> str:
        title   = scheme.get("title", "Unknown Scheme")
        desc    = scheme.get("description", "")
        url     = scheme.get("url", "")
        tags    = ", ".join(scheme.get("tags", [])) or "General"

        sections = {
            "eligibility": ("✅ **Eligibility**", scheme.get("eligibility", "")),
            "benefits":    ("💰 **Benefits**",    scheme.get("benefits", "")),
            "application": ("📝 **How to Apply**", scheme.get("application_process", "")),
            "documents":   ("📄 **Documents Required**",
                            "\n".join(f"• {d}" for d in scheme.get("documents_required", []))),
        }

        card = f"### 🏛️ {title}\n\n{desc}\n\n"
        card += f"**Ministry:** {scheme.get('ministry', 'Government of India')}\n"
        card += f"**Category:** {scheme.get('category', 'General')} | **Tags:** {tags}\n\n"

        if intent in sections:
            header, content = sections[intent]
            if content:
                card += f"{header}\n{content}\n\n"
        else:
            # Show all sections
            for _, (header, content) in sections.items():
                if content:
                    card += f"{header}\n{content}\n\n"

        if url:
            card += f"🔗 [Official Website]({url})\n"
        return card.strip()

    def compose(self, intent: str, results: list[dict], query: str) -> str:
        if intent == "greeting":
            return self.GREETING_MSG
        if intent == "farewell":
            return self.FAREWELL_MSG
        if not results:
            return self.NO_RESULT_MSG

        if len(results) == 1:
            return self.scheme_card(results[0], intent)

        # Multiple results
        response = f"I found **{len(results)} relevant schemes** for *\"{query}\"*:\n\n"
        response += "---\n\n"
        for i, scheme in enumerate(results, 1):
            response += f"**{i}.** " + self.scheme_card(scheme, intent) + "\n\n---\n\n"
        return response.strip()


# ─────────────────────────────────────────────
#  PolicyBot Engine (inference)
# ─────────────────────────────────────────────
class PolicyBotEngine:
    """Combines intent classifier + retriever + response generator."""

    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.classifier = None
        self.retriever   = None
        self.generator   = ResponseGenerator()

    def load(self):
        clf_path = os.path.join(self.model_dir, "intent_classifier.pkl")
        ret_path = os.path.join(self.model_dir, "scheme_retriever.pkl")

        if not os.path.exists(clf_path) or not os.path.exists(ret_path):
            logger.info("Models not found – running training pipeline …")
            train()

        self.classifier = IntentClassifier.load(clf_path)
        self.retriever  = SchemeRetriever.load(ret_path)
        logger.info("PolicyBot engine loaded.")

    def chat(self, query: str, top_k: int = 3) -> dict:
        intent, confidence = self.classifier.predict(query)
        results = []

        if intent not in ("greeting", "farewell"):
            results = self.retriever.query(query, top_k=top_k)

        response = self.generator.compose(intent, results, query)

        return {
            "query":      query,
            "intent":     intent,
            "confidence": round(confidence, 3),
            "schemes":    results,
            "response":   response,
            "timestamp":  datetime.utcnow().isoformat(),
        }


# ─────────────────────────────────────────────
#  Training Entry Point
# ─────────────────────────────────────────────
def train():
    logger.info("=" * 60)
    logger.info("PolicyBot AI – Training Pipeline")
    logger.info("=" * 60)

    # Load scheme data
    schemes_path = os.path.join(DATA_DIR, "schemes.json")
    if os.path.exists(schemes_path):
        with open(schemes_path, encoding="utf-8") as f:
            schemes = json.load(f)
        logger.info("Loaded %d schemes from %s", len(schemes), schemes_path)
    else:
        logger.warning("Scheme data not found – running scraper to generate seed data.")
        from scraper import SchemesScraper
        scraper = SchemesScraper()
        schemes = scraper.run(use_seed=True, live_scrape=False)

    # Train retriever
    retriever = SchemeRetriever()
    retriever.fit(schemes)
    retriever.save(os.path.join(MODEL_DIR, "scheme_retriever.pkl"))

    # Train intent classifier
    clf = IntentClassifier()
    clf.fit()
    clf.save(os.path.join(MODEL_DIR, "intent_classifier.pkl"))

    # Save metadata
    meta = {
        "trained_at":   datetime.utcnow().isoformat(),
        "num_schemes":  len(schemes),
        "num_intents":  len(IntentClassifier.LABEL_DESCRIPTIONS),
        "model_version": "1.0.0",
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Training complete. Models saved to '%s/'.", MODEL_DIR)
    return meta


# ─────────────────────────────────────────────
#  MLOps: Incremental Update
# ─────────────────────────────────────────────
def mlops_update():
    """Re-scrape and retrain – designed to be scheduled (cron/Airflow)."""
    logger.info("MLOps update triggered at %s", datetime.utcnow().isoformat())
    from scraper import SchemesScraper

    scraper = SchemesScraper(headless=True)
    # Enable live_scrape=True in production
    schemes = scraper.run(use_seed=True, live_scrape=False)

    # Backup old models
    import shutil
    backup_dir = os.path.join(MODEL_DIR, f"backup_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}")
    if os.path.exists(MODEL_DIR):
        shutil.copytree(MODEL_DIR, backup_dir, dirs_exist_ok=True)
        logger.info("Old models backed up → %s", backup_dir)

    train()
    logger.info("MLOps update complete.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "update":
        mlops_update()
    else:
        meta = train()
        print("\n✅ Training complete:", json.dumps(meta, indent=2))

        # Quick smoke test
        print("\n─── Smoke Test ───")
        bot = PolicyBotEngine()
        bot.load()
        for q in ["hi", "schemes for farmers", "eligibility for mudra loan"]:
            r = bot.chat(q)
            print(f"\nQ: {q}")
            print(f"Intent: {r['intent']} ({r['confidence']:.2f})")
            print(r["response"][:300], "…")
