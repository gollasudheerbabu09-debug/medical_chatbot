"""Old vs new MedAI retrieval on real MedQuAD, keyword (BM25) part only — dense/re-ranker need Hugging Face."""
import re, sys, time
import pandas as pd
import sys; sys.path.insert(0, "space")
import rag
from load_medquad import load

TEMPLATE = re.compile(r"these resources (from medlineplus )?(offer information|address)|human phenotype ontology|"
                      r"medlineplus medical dictionary|table below includes how often", re.I)

# ---- the OLD pipeline (as deployed): basic cleaning + 180-word windows, no template filtering
def old_chunks(df, size=180, overlap=40):
    out, seen = [], set()
    for _, r in df.iterrows():
        if r.Answer in seen: continue
        seen.add(r.Answer); w = r.Answer.split(); step = size - overlap
        for s in range(0, max(len(w), 1), step):
            out.append({"source_question": r.Question, "passage": " ".join(w[s:s+size]),
                        "text": r.Question + "\n" + " ".join(w[s:s+size])})
            if s + size >= len(w): break
    return out

raw = load(sys.argv[1])
t = time.time()
old_df = rag.clean_df(raw, filter_boilerplate=False)
new_df = rag.clean_df(raw, filter_boilerplate=True, verbose=True)
print(f"cleaning time: {time.time()-t:.1f}s")

old, new = old_chunks(old_df), rag.build_chunks(new_df)
for name, ch in [("OLD", old), ("NEW", new)]:
    tmpl = sum(bool(TEMPLATE.search(c["passage"])) for c in ch)
    print(f"{name}: {len(ch):>6} chunks | containing template text: {tmpl:>5} ({tmpl/len(ch):.1%})")

t = time.time()
bm_old = rag.BM25([rag.bm25_tokenize(c["text"]) for c in old])
bm_new = rag.BM25([rag.bm25_tokenize(c["text"]) for c in new])
print(f"BM25 build time (both): {time.time()-t:.1f}s")

# natural user questions + a keyword that the right passages must be about
TESTS = [
    ("What are the symptoms of iron deficiency anemia?", "anemia"),
    ("How is type 2 diabetes treated?", "diabetes"),
    ("Is cystic fibrosis inherited?", "cystic fibrosis"),
    ("What causes glaucoma?", "glaucoma"),
    ("What are the treatments for polycythemia vera?", "polycythemia"),
    ("What are the signs of Parkinson's disease?", "parkinson"),
    ("How do you diagnose celiac disease?", "celiac"),
    ("What is TAR syndrome?", "tar syndrome"),
    ("Who is at risk for osteoporosis?", "osteoporosis"),
    ("How can kidney stones be prevented?", "kidney stones"),
    ("What are the symptoms of breast cancer?", "breast cancer"),
    ("Is Huntington disease genetic?", "huntington"),
    ("What causes high blood pressure?", "blood pressure"),
    ("How many people get sickle cell disease?", "sickle cell"),
    ("What is the outlook for amyotrophic lateral sclerosis?", "amyotrophic"),
]

def evaluate(bm, chunks, k=3, show=False):
    on_topic = tmpl = top1 = 0
    for q, key in TESTS:
        hits = [chunks[i] for i, _ in bm.search(q, k)]
        ok = [key in (h["source_question"] + " " + h["passage"]).lower() for h in hits]
        on_topic += sum(ok); top1 += ok[0] if ok else 0
        tmpl += sum(bool(TEMPLATE.search(h["passage"])) for h in hits)
        if show:
            print(f"\nQ: {q}")
            for h, good in zip(hits, ok):
                flag = "TEMPLATE " if TEMPLATE.search(h["passage"]) else ""
                print(f"   {'✓' if good else '✗'} {flag}{h['source_question'][:70]}  | {h['passage'][:80]}…")
    n = len(TESTS)
    return {"top-1 on topic": f"{top1}/{n}", "top-3 on topic": f"{on_topic}/{n*k}",
            "template passages in top-3": f"{tmpl}/{n*k}"}

print("\n================ OLD index ================"); r_old = evaluate(bm_old, old, show=True)
print("\n================ NEW index ================"); r_new = evaluate(bm_new, new, show=True)
print("\n================ SUMMARY (BM25 keyword search, 15 questions, top-3) ================")
print(pd.DataFrame({"OLD": r_old, "NEW": r_new}))

# RRF demo: fusing two rankings
print("\nRRF fusion example:", rag.rrf_fuse([[5, 2, 9], [2, 7, 5]]))
