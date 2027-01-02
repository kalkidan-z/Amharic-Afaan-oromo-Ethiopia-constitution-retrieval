from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = Path("data/processed")
OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)
ALPHA = 0.75


def load_passages(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    text_col = next(c for c in ["text_normalized", "text_clean", "text"] if c in df.columns)
    title_col = next((c for c in ["title_normalized", "title"] if c in df.columns), None)
    art_col = next((c for c in ["article_no", "article"] if c in df.columns), None)
    titles = df[title_col].fillna("").astype(str) if title_col else ""
    return pd.DataFrame({
        "article_no": df[art_col].astype(int),
        "corpus_text": (titles + " " + df[text_col].fillna("").astype(str)).str.strip(),
    })


def load_queries(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    q_col = "query_normalized" if "query_normalized" in df.columns else "query"
    gt_col = "correct_article_no" if "correct_article_no" in df.columns else "article_no"
    split_col = df["split"].fillna("all").astype(str) if "split" in df.columns else "all"
    return pd.DataFrame({
        "query_id": df["query_id"] if "query_id" in df.columns else np.arange(len(df)),
        "split": split_col,
        "query": df[q_col].fillna("").astype(str),
        "gold_article": df[gt_col].astype(int),
    })


am_path = DATA_DIR / "amharic_passages_normalized.csv"
if not am_path.exists():
    am_path = DATA_DIR / "am_passages_normalized.csv"
om_path = DATA_DIR / "oromo_passages_normalized.csv"

am_df = load_passages(am_path)
om_df = load_passages(om_path)

am_q = load_queries(DATA_DIR / "queries_amharic_normalized.csv")
om_q = load_queries(DATA_DIR / "queries_oromo_normalized.csv")

model = SentenceTransformer("sentence-transformers/LaBSE")
am_emb = model.encode(am_df["corpus_text"].tolist(), normalize_embeddings=True, show_progress_bar=False)
om_emb = model.encode(om_df["corpus_text"].tolist(), normalize_embeddings=True, show_progress_bar=False)

am_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
om_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
am_tfidf = am_vec.fit_transform(am_df["corpus_text"].tolist())
om_tfidf = om_vec.fit_transform(om_df["corpus_text"].tolist())


def eval_direction(name, method, queries_df, target_df, target_emb, vec=None, tfidf_mat=None):
    q_texts = queries_df["query"].tolist()
    q_emb = model.encode(q_texts, normalize_embeddings=True, show_progress_bar=False)
    dense = cosine_similarity(q_emb, target_emb)

    if method == "tfidf_baseline":
        scores = cosine_similarity(vec.transform(q_texts), tfidf_mat)
    elif method == "hybrid":
        lex = cosine_similarity(vec.transform(q_texts), tfidf_mat)
        scores = ALPHA * dense + (1.0 - ALPHA) * lex
    else:
        scores = dense

    rows = []
    hits1, hits3, rr = [], [], []
    target_arts = target_df["article_no"].to_numpy()
    for i, row in enumerate(queries_df.itertuples(index=False)):
        order = np.argsort(-scores[i])
        top_arts = target_arts[order[:3]].tolist()
        ranked_arts = target_arts[order].tolist()
        gold = row.gold_article
        h1 = int(top_arts[0] == gold)
        h3 = int(gold in top_arts)
        rank = (ranked_arts.index(gold) + 1) if gold in ranked_arts else None
        mrr_i = (1.0 / rank) if rank is not None else 0.0
        hits1.append(h1)
        hits3.append(h3)
        rr.append(mrr_i)
        rows.append({
            "direction": name,
            "method": method,
            "split": row.split,
            "query_id": row.query_id,
            "query": row.query,
            "gold_article": gold,
            "top1": top_arts[0],
            "top3": str(top_arts),
            "hit@1": h1,
            "hit@3": h3,
            "mrr": round(mrr_i, 4),
        })

    summary = {
        "direction": name,
        "method": method,
        "n_queries": len(queries_df),
        "top1_acc": round(float(np.mean(hits1)), 4),
        "top3_acc": round(float(np.mean(hits3)), 4),
        "mrr": round(float(np.mean(rr)), 4),
    }
    return summary, rows


summaries, details = [], []
for name, method, qdf, tdf, temb, v, tmat in [
    ("Am→Am", "tfidf_baseline", am_q, am_df, am_emb, am_vec, am_tfidf),
    ("Am→Am", "hybrid",         am_q, am_df, am_emb, am_vec, am_tfidf),
    ("Om→Om", "tfidf_baseline", om_q, om_df, om_emb, om_vec, om_tfidf),
    ("Om→Om", "hybrid",         om_q, om_df, om_emb, om_vec, om_tfidf),
    ("Am→Om", "labse_dense",    am_q, om_df, om_emb, None,   None),
    ("Om→Am", "labse_dense",    om_q, am_df, am_emb, None,   None),
]:
    s, r = eval_direction(name, method, qdf, tdf, temb, v, tmat)
    summaries.append(s)
    details.extend(r)

summary_df = pd.DataFrame(summaries)
details_df = pd.DataFrame(details)

summary_df.to_csv(OUT_DIR / "eval_4way_summary.csv", index=False)
details_df.to_csv(OUT_DIR / "eval_per_query_predictions.csv", index=False)

# Also save a split breakdown (train / val / test if present)
split_df = (
    details_df.groupby(["direction", "method", "split"], as_index=False)
    .agg(n_queries=("hit@1", "count"), top1_acc=("hit@1", "mean"), top3_acc=("hit@3", "mean"), mrr=("mrr", "mean"))
    .round(4)
)
split_df.to_csv(OUT_DIR / "eval_4way_by_split.csv", index=False)

print("=== OVERALL 4-WAY SUMMARY ===")
print(summary_df.to_string(index=False))
print("\n=== BY SPLIT ===")
print(split_df.to_string(index=False))
