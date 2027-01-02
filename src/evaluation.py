"""Retrieval evaluation utilities."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


class TfidfBaselineRetriever:
    """Same-language character n-gram TF-IDF baseline."""

    def __init__(self, corpus_df: pd.DataFrame):
        self.models: dict[str, tuple[TfidfVectorizer, np.ndarray, pd.DataFrame]] = {}
        for lang, sub in corpus_df.groupby("language"):
            sub = sub.reset_index(drop=True)
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            mat = vec.fit_transform(sub["text_norm"].tolist())
            self.models[lang] = (vec, mat, sub)

    def retrieve(self, query: str, target_lang: str, top_k: int = 3) -> list[dict]:
        vec, mat, sub = self.models[target_lang]
        scores = cosine_similarity(vec.transform([query]), mat).ravel()
        top_idx = np.argsort(-scores)[:top_k]
        return [
            {
                "passage_id": sub.loc[i, "passage_id"],
                "article_no": int(sub.loc[i, "article_no"]),
                "language": target_lang,
                "title": sub.loc[i, "title"],
                "text": sub.loc[i, "text_norm"],
                "score": float(scores[i]),
            }
            for i in top_idx
        ]


class CrossLingualRetriever:
    """LaBSE cross-lingual retriever with L2 normalization and optional same-lang hybrid fix."""

    def __init__(
        self,
        corpus_df: pd.DataFrame,
        model_name: str = "sentence-transformers/LaBSE",
        hybrid_alpha: float = 0.25,
    ):
        if SentenceTransformer is None:
            raise ImportError("Install sentence-transformers to use CrossLingualRetriever.")
        self.corpus = corpus_df.reset_index(drop=True)
        self.hybrid_alpha = hybrid_alpha
        self.model = SentenceTransformer(model_name)

        texts = (self.corpus["title_normalized"].fillna("") + ". " + self.corpus["text_norm"]).tolist()
        emb = self.model.encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
        self.doc_emb = self._l2_normalize(emb)

        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.doc_tfidf = self.char_vec.fit_transform(self.corpus["text_norm"].tolist())

    @staticmethod
    def _l2_normalize(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def retrieve(
        self,
        query: str,
        target_lang: str | None = None,
        query_lang: str | None = None,
        top_k: int = 3,
    ) -> list[dict]:
        q_emb = self._l2_normalize(self.model.encode([query], show_progress_bar=False, convert_to_numpy=True))
        scores = (self.doc_emb @ q_emb.T).ravel()

        # Hybrid lexical fix for same-language queries (helps Oromo qubee & Amharic morphology)
        if query_lang and target_lang and query_lang == target_lang and self.hybrid_alpha > 0:
            lex_scores = cosine_similarity(self.char_vec.transform([query]), self.doc_tfidf).ravel()
            scores = (1.0 - self.hybrid_alpha) * scores + self.hybrid_alpha * lex_scores

        mask = np.ones(len(self.corpus), dtype=bool)
        if target_lang:
            mask = (self.corpus["language"] == target_lang).to_numpy()

        candidate_indices = np.where(mask)[0]
        ranked = candidate_indices[np.argsort(-scores[candidate_indices])[:top_k]]

        return [
            {
                "passage_id": self.corpus.loc[i, "passage_id"],
                "article_no": int(self.corpus.loc[i, "article_no"]),
                "language": self.corpus.loc[i, "language"],
                "title": self.corpus.loc[i, "title"],
                "text": self.corpus.loc[i, "text_norm"],
                "score": float(scores[i]),
            }
            for i in ranked
        ]