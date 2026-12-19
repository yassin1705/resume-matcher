"""Chargement du corpus et matrices de similarité offre × CV."""
from pathlib import Path
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from .parser import process
from .embeddings import EmbeddingService

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = {"experience": 0.5, "education": 0.2, "skills": 0.3, "languages": 0.0}


def load_folder(root, kind, parse=True):
    docs = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(folder.rglob("*")):
            if not f.is_file() or f.suffix.lower() not in {".pdf", ".txt"}:
                continue
            doc = {"id": f.relative_to(root).as_posix(), "discipline": folder.name}
            if parse:
                data = process(str(f), kind=kind)
                doc.update(sections=data["sections"], title=data.get("title"),
                           conf=data["meta"]["parse_confidence"],
                           ocr_attempted=data["meta"]["ocr_used"])
            docs.append(doc)
    if not docs:
        raise ValueError(f"Aucun document dans {root}")
    return docs


def load_dataset(data=ROOT / "data", parse=True):
    return (load_folder(data / "resums", "cv", parse),
            load_folder(data / "offers", "offer", parse))


def _strip(w):
    return "".join(c for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c))

FR_STOP = """a au aux avec ce ces cet cette dans de des du elle elles en et eux il ils je la le les leur leurs
lui ma mais me meme memes mes moi mon ne nos notre nous on ou par pas pour qu que quel quelle qui sa se ses
son sur ta te tes toi ton tu un une vos votre vous c d j l m n s t y ete etre est sont sera ont avoir fait
faire plus tout tous aussi comme ainsi chez entre sans sous vers cadre afin ans an""".split()
STOP = sorted(set(ENGLISH_STOP_WORDS) | {_strip(w) for w in FR_STOP})

def make_vectorizer():
    return TfidfVectorizer(
        lowercase=True, strip_accents="unicode", stop_words=STOP,
        token_pattern=r"(?u)\b\w[\w+#]*",      # garde c++, c#
        ngram_range=(1, 2), sublinear_tf=True, min_df=1)

def tfidf_scores(offer_texts, cv_texts):
    """Similarité cosinus [n_offres, n_cv]. IDF appris sur offers + CV."""
    try:
        X = make_vectorizer().fit_transform(cv_texts + offer_texts)
    except ValueError as exc:                       # vocabulaire vide
        if "empty vocabulary" not in str(exc):
            raise
        return np.zeros((len(offer_texts), len(cv_texts)))
    return cosine_similarity(X[len(cv_texts):], X[:len(cv_texts)])


def score_documents(offers, cvs, method, weights=WEIGHTS, encoder=None):
    """Même découpage et mêmes pondérations pour les deux représentations."""
    if method == "MiniLM":
        compare = (encoder or EmbeddingService()).similarity_matrix
    elif method == "TF-IDF":
        compare = tfidf_scores
    else:
        raise ValueError(method)
    def texts(docs, keys):
        return [" ".join(d["sections"][k] for k in keys) for d in docs]

    def similarity(keys):
        return compare(texts(offers, keys), texts(cvs, keys))

    global_scores = similarity(weights)
    sections = {k: similarity([k]) for k, w in weights.items() if w > 0}
    weighted = global_scores.copy()
    for i, offer in enumerate(offers):
        active = [k for k in sections if offer["sections"][k].strip()]
        if active:
            total = sum(weights[k] for k in active)
            weighted[i] = sum(weights[k] / total * sections[k][i] for k in active)
    return {f"{method} global": global_scores, f"{method} pondéré": weighted,
            **{f"{method} · {k}": mat for k, mat in sections.items()}}


def hybrid_scores(lexical, semantic, alpha=0.5):
    '''Fusion après normalisation min-max indépendante pour chaque offre.'''
    def normalize(scores):
        span = np.ptp(scores, axis=1, keepdims=True)
        return np.divide(scores - scores.min(axis=1, keepdims=True), span,
                         out=np.zeros_like(scores, dtype=float), where=span > 0)
    return alpha * normalize(lexical) + (1 - alpha) * normalize(semantic)
