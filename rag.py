"""
rag.py — MedAI data cleaning + advanced (hybrid) retrieval.

Shared by the training notebook, the index-building cell and the Streamlit app.

Pipeline
    MedQuAD -> clean (remove template / boilerplate answers) -> sentence-aware chunks
            -> dense vectors (bge-small) in FAISS  +  keyword index (BM25)
    query   -> dense top-N  +  BM25 top-N  -> Reciprocal Rank Fusion
            -> cross-encoder re-ranking -> relevance threshold -> top-K passages -> prompt

Heavy libraries (faiss, sentence-transformers, datasets, sklearn) are imported lazily,
so the pure-Python parts can be tested without a GPU.
"""
import json
import math
import os
import re
from array import array
from collections import defaultdict

DATASET_ID = "prithvi1029/medquad-medical-qa"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"                      # 384-d bi-encoder for dense search
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"       # ~90 MB cross-encoder, fast on CPU
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SEED = 42
MIN_ANSWER_WORDS = 20      # for answers that had template text removed (e.g. empty symptom tables)
MIN_PLAIN_WORDS = 5        # for normal answers: short factual answers ("occurs in 1 in 16,000") are kept

SYSTEM_PROMPT = (
    "You are MedAI, a careful medical information assistant. "
    "Answer the user's medical question accurately and concisely. "
    "When context passages are provided, base your answer on them and do not invent facts "
    "that are not supported. If the context does not contain the answer, say so briefly and "
    "give general guidance. You do not diagnose; recommend seeing a healthcare professional "
    "when appropriate."
)


# =============================================================================
# 1. Cleaning — MedQuAD contains many template answers that teach the model to
#    repeat the same text and pollute retrieval.
# =============================================================================
# Whole answers that are only lists of links/resources -> dropped entirely.
_RESOURCE_ONLY = re.compile(
    r"^\s*these resources (?:from medlineplus )?(?:offer information about|address) the diagnosis", re.I)

# Sentences that are template text (Human Phenotype Ontology / GARD frequency notes).
_BOILERPLATE_SENTENCE = re.compile(
    r"human phenotype ontology|medlineplus medical dictionary|table below includes how often|"
    r"orphanet|frequency of a sign or symptom|frequency may also be listed|\bfraction\b|25/25|"
    r"no information on frequency|may be rare or common|based on a specific study|"
    r"watch the video|to enlarge the video|to reduce the video|click the brackets|press the escape", re.I)

# Table headers that survive HTML-to-text conversion.
_TABLE_HEADERS = re.compile(r"\bsigns and symptoms\s+(?=approximate number)|approximate number of patients \(when available\)", re.I)

# Many answers start by repeating the question: "What are the signs and symptoms of X? ..."
_LEADING_QUESTION = re.compile(r"^\s*(what|how|who|is|are|can|does|do|why|when)\b[^?]{3,200}\?\s+", re.I)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def split_sentences(text):
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def clean_answer(text):
    """Remove the repeated question, template sentences and leftover table headers."""
    text = _LEADING_QUESTION.sub("", text.strip())
    kept = [s for s in split_sentences(text) if not _BOILERPLATE_SENTENCE.search(s)]
    text = " ".join(kept)
    text = _TABLE_HEADERS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_df(df, filter_boilerplate=True, verbose=False):
    """Nulls, whitespace, template answers, too-short answers and duplicates."""
    n0 = len(df)
    df = df.dropna(subset=["Question", "Answer"]).copy()
    df["Question"] = df["Question"].astype(str).str.strip()
    df["Answer"] = df["Answer"].astype(str).str.strip()
    df = df[(df["Question"] != "") & (df["Answer"] != "")]
    n_basic = len(df)

    n_resource = n_short = 0
    if filter_boilerplate:
        resource_mask = df["Answer"].str.contains(_RESOURCE_ONLY)
        n_resource = int(resource_mask.sum())
        df = df[~resource_mask].copy()
        had_template = df["Answer"].map(lambda a: any(_BOILERPLATE_SENTENCE.search(x) for x in split_sentences(a)))
        df["Answer"] = df["Answer"].map(clean_answer)
        n_words = df["Answer"].str.split().str.len()
        short_mask = (had_template & (n_words < MIN_ANSWER_WORDS)) | (n_words < MIN_PLAIN_WORDS)
        n_short = int(short_mask.sum())
        df = df[~short_mask]

    df = df.drop_duplicates(subset=["Question", "Answer"]).reset_index(drop=True)
    if verbose:
        print(f"rows: raw {n0} -> after nulls/empty {n_basic} -> resource-list answers removed {n_resource} "
              f"-> too short after cleaning removed {n_short} -> after de-duplication {len(df)}")
    return df


def split_df(df, seed=SEED):
    """80 / 10 / 10 split, identical everywhere because the seed is fixed."""
    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(df, test_size=0.20, random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=seed)
    return (train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True))


def load_medquad():
    from datasets import load_dataset
    return load_dataset(DATASET_ID)["train"].to_pandas()


def load_splits(verbose=False):
    return split_df(clean_df(load_medquad(), verbose=verbose))


# =============================================================================
# 2. Sentence-aware chunking
# =============================================================================
def chunk_text(text, max_words=160, overlap_sentences=1):
    """Pack whole sentences into chunks of <= max_words; repeat the last sentence in the next chunk."""
    sentences = []
    for s in split_sentences(text):                       # hard-split extremely long "sentences" (lists)
        words = s.split()
        for i in range(0, len(words), max_words):
            sentences.append(" ".join(words[i:i + max_words]))

    chunks, current, length = [], [], 0
    for s in sentences:
        n = len(s.split())
        if current and length + n > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            length = sum(len(x.split()) for x in current)
            if length + n > max_words:                    # overlap sentence too long to carry over
                current, length = [], 0
        current.append(s)
        length += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunks(df, exclude_answers=None, max_words=160, overlap_sentences=1):
    """One record per chunk. The question is prepended as a title so the chunk says what it is about."""
    exclude, seen, chunks = set(exclude_answers or []), set(), []
    for _, row in df.iterrows():
        answer = row["Answer"]
        if answer in exclude or answer in seen:
            continue
        seen.add(answer)
        for part, piece in enumerate(chunk_text(answer, max_words, overlap_sentences)):
            chunks.append({
                "id": len(chunks),
                "source_question": row["Question"],
                "qtype": str(row.get("qtype", "")),
                "part": part,
                "passage": piece,
                "text": f"{row['Question']}\n{piece}",
            })
    return chunks


# =============================================================================
# 3. Keyword search — BM25 (no extra dependency, compact inverted index)
# =============================================================================
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = set("""a an the of and or to in on for is are was were be been being what which who whom how why
when where do does did can could should would will with by from as at this that these those it its into about
than then there their they them i you your we our my me am not no if so such also may might more most other
some any each have has had""".split())


def bm25_tokenize(text):
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    """Okapi BM25 over an inverted index stored in compact arrays."""

    def __init__(self, tokenized_docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(tokenized_docs)
        self.doc_len = array("I", (len(d) for d in tokenized_docs))
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        postings = defaultdict(lambda: (array("I"), array("H")))
        for doc_id, tokens in enumerate(tokenized_docs):
            counts = defaultdict(int)
            for t in tokens:
                counts[t] += 1
            for t, tf in counts.items():
                ids, tfs = postings[t]
                ids.append(doc_id)
                tfs.append(min(tf, 65535))
        self.postings = dict(postings)
        self.idf = {t: math.log(1 + (self.n_docs - len(ids) + 0.5) / (len(ids) + 0.5))
                    for t, (ids, _) in self.postings.items()}

    def search(self, query, top_n=30):
        scores = defaultdict(float)
        for t in set(bm25_tokenize(query)):
            if t not in self.postings:
                continue
            ids, tfs = self.postings[t]
            idf = self.idf[t]
            for doc_id, tf in zip(ids, tfs):
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avg_len)
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_n]


def rrf_fuse(rankings, k=60):
    """Reciprocal Rank Fusion: combine several ranked ID lists without comparing raw scores."""
    fused = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] += 1.0 / (k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)


# =============================================================================
# 4. Models + FAISS index
# =============================================================================
def load_embedder(device=None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device=device)


def load_reranker(device=None):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device=device)


def build_index(chunks, embedder, out_dir, batch_size=64):
    import faiss
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    vecs = embedder.encode([c["text"] for c in chunks], batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    index = faiss.IndexFlatIP(vecs.shape[1])              # unit vectors: inner product == cosine
    index.add(vecs)
    faiss.write_index(index, os.path.join(out_dir, "medquad.faiss"))
    with open(os.path.join(out_dir, "chunks.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return index


# =============================================================================
# 5. Hybrid retriever: dense + BM25 -> RRF -> cross-encoder re-rank -> threshold
# =============================================================================
class HybridRetriever:
    def __init__(self, index_dir, embedder=None, reranker=None):
        import faiss
        self.index = faiss.read_index(os.path.join(index_dir, "medquad.faiss"))
        with open(os.path.join(index_dir, "chunks.jsonl"), encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        for c in self.chunks:                              # indexes built by older versions
            c.setdefault("passage", c["text"].split("\n", 1)[-1])
        self.embedder = embedder or load_embedder()
        self.reranker = reranker
        self.bm25 = BM25([bm25_tokenize(c["text"]) for c in self.chunks])

    def _dense(self, query, top_n):
        import numpy as np
        q = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)
        scores, ids = self.index.search(q, top_n)
        return q[0], [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def search(self, query, k=3, candidates=30, min_dense=0.40, min_rerank=-1.0, max_per_source=2):
        """Return up to k relevant chunks (dicts) with 'score', 'dense' and 'bm25' fields."""
        q_vec, dense_hits = self._dense(query, candidates)
        bm25_hits = self.bm25.search(query, candidates)
        dense_score = dict(dense_hits)
        bm25_score = dict(bm25_hits)

        fused = rrf_fuse([[i for i, _ in dense_hits], [i for i, _ in bm25_hits]])[:candidates]

        # cosine for keyword-only hits too, so every candidate passes the same sanity gate
        pool, seen_text = [], set()
        for i in fused:
            if i not in dense_score:
                dense_score[i] = float(q_vec @ self.index.reconstruct(i))
            key = self.chunks[i]["passage"][:200].lower()
            if dense_score[i] < min_dense or key in seen_text:
                continue
            seen_text.add(key)
            pool.append(i)

        if self.reranker is not None and pool:
            rr = self.reranker.predict([(query, self.chunks[i]["text"]) for i in pool])
            ranked = [(i, float(s)) for i, s in sorted(zip(pool, rr), key=lambda x: x[1], reverse=True)
                      if s >= min_rerank]
        else:
            ranked = [(i, dense_score[i]) for i in pool]

        results, per_source = [], defaultdict(int)
        for i, score in ranked:
            c = self.chunks[i]
            if per_source[c["source_question"]] >= max_per_source:
                continue
            per_source[c["source_question"]] += 1
            results.append({**c, "score": score, "dense": dense_score[i], "bm25": bm25_score.get(i, 0.0)})
            if len(results) == k:
                break
        return results


Retriever = HybridRetriever          # backward-compatible name used by the training notebook


# =============================================================================
# 6. Prompt, output checks and extractive fallback
# =============================================================================
def build_messages(question, contexts=None, history=None):
    """Chat messages in the same format the model was fine-tuned on (system + user)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history or []
    if contexts:
        ctx = "\n\n".join(f"Topic: {c['source_question']}\n{c['passage']}" for c in contexts)
        user = (f"Reference passages:\n{ctx}\n\n"
                f"Question: {question}\n"
                "Answer the question in your own words using only the relevant reference passages.")
    else:
        user = question
    messages.append({"role": "user", "content": user})
    return messages


_GENERIC_OUTPUT = ("these resources from medlineplus", "these resources address the diagnosis",
                   "human phenotype ontology provides", "medlineplus medical dictionary",
                   "reference passages", "topic:")


def is_generic_answer(answer, previous_answer=None):
    """True when the model produced template text, almost nothing, or repeated its last answer."""
    a = answer.strip().lower()
    if len(a.split()) < 8 or any(p in a for p in _GENERIC_OUTPUT):
        return True
    if previous_answer and a[:150] == previous_answer.strip().lower()[:150]:
        return True
    return False


def extractive_answer(contexts, max_words=140):
    """Fallback: show the most relevant MedQuAD passage itself."""
    words = contexts[0]["passage"].split()
    text = " ".join(words[:max_words]) + (" …" if len(words) > max_words else "")
    return f"According to the MedQuAD reference on *{contexts[0]['source_question']}*:\n\n{text}"
