# 🩺 MedAI — Medical Question Answering with Qwen2.5 + QLoRA + Hybrid RAG

A medical question-answering chatbot built by fine-tuning **Qwen2.5-Instruct** with **QLoRA** on the
**MedQuAD** dataset (NIH sources) and grounding answers with an **advanced hybrid RAG pipeline**:
dense search (FAISS) + keyword search (BM25), Reciprocal Rank Fusion, cross-encoder re-ranking, and a
**grounding check** that replaces unsupported generated answers with sentences from the sources.

> ⚠️ Educational project — **not medical advice**. MedAI cannot diagnose or treat. Consult a qualified healthcare professional.

## 🔗 Links

| What | Link |
|---|---|
| 🚀 **Live demo (Streamlit, Qwen2.5-0.5B, CPU)** | **https://YOUR-APP-NAME.streamlit.app** |
| 🤗 Deployed model — Qwen2.5-0.5B, LoRA merged | https://huggingface.co/Sudheer2002/qwen2.5-0.5b-medquad-merged |
| 🤗 LoRA adapter — Qwen2.5-0.5B | https://huggingface.co/Sudheer2002/qwen2.5-0.5b-medquad-qlora |
| 🤗 LoRA adapter — Qwen2.5-1.5B (main results) | https://huggingface.co/Sudheer2002/qwen2.5-1.5b-medquad-qlora |
| 🤗 RAG index (FAISS + chunks) | https://huggingface.co/datasets/Sudheer2002/medquad-faiss-index |
| 📓 1.5B GPU demo (Kaggle + Gradio link) | [`notebooks/run_1p5b_demo_cell.py`](notebooks/run_1p5b_demo_cell.py) |
| 💻 Source code | https://github.com/gollasudheerbabu09-debug/medical_chatbot |

The free Streamlit tier has no GPU and ~2.7 GB of memory, so the live demo uses **Qwen2.5-0.5B** fine-tuned
with the same pipeline. The **1.5B** model (main results) runs on a Kaggle GPU with the notebook above.
The app sleeps when unused — the first visit can take a minute or two to wake it up.

## 🏗️ Architecture

```
TRAINING     MedQuAD (16,407 QA pairs) -> cleaning -> Qwen chat template -> train / val / test (80/10/10)
             -> 4-bit NF4 frozen Qwen2.5 + LoRA adapters (r = 16, attention + MLP, ~1.2% trainable)
             -> cross-entropy on answer tokens only -> paged 8-bit AdamW -> LoRA adapter

DATA CLEAN   remove link-list answers ("These resources from MedlinePlus...") and template sentences
             (Human Phenotype Ontology tables, video instructions) -> 13,329 answers

INDEX        sentence-aware chunks (<= 160 words, 1-sentence overlap) -> 23,667 chunks
             -> BAAI/bge-small-en-v1.5 vectors in FAISS (cosine)   +   BM25 keyword index

QUERY        question -> dense top-30 + BM25 top-30 -> Reciprocal Rank Fusion
             -> cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2) -> relevance threshold -> top-3 passages
             (no relevant passage -> the app declines instead of guessing)

ANSWER       passages + question -> fine-tuned Qwen2.5 (greedy decoding)
             -> grounding check: numbers must appear in the sources + >= 60% of sentences semantically supported
             -> pass: show generated answer   |   fail: show the most relevant source sentences
```

## 📊 Results

### Fine-tuning — Qwen2.5-1.5B (2,000 examples, 1 epoch, Kaggle T4)

| Model | ROUGE-L | BERTScore-F1 |
|---|---|---|
| Qwen2.5-1.5B (base) | 0.140 | 0.773 |
| + QLoRA fine-tuning | 0.240 | **0.807** |
| + QLoRA + RAG | **0.263** | 0.800 |

Validation loss **1.213**, perplexity **3.36** · 50 held-out test questions.

![Training and validation loss](docs/loss_curve.png)

### Deployed model — Qwen2.5-0.5B (4,000 examples, 1 epoch)

| Model | ROUGE-L | BERTScore-F1 |
|---|---|---|
| Qwen2.5-0.5B (base) | 0.121 | 0.756 |
| + QLoRA fine-tuning | **0.226** | **0.793** |
| + QLoRA + RAG (basic RAG) | 0.223 | 0.783 |

Validation loss **1.400**, perplexity **4.06**.

### Retrieval — basic RAG vs. advanced hybrid RAG

| | Basic RAG (first version) | Advanced hybrid RAG |
|---|---|---|
| Chunks containing template text | 4,573 of 28,034 (**16.3%**) | **0** |
| Template passages in top-3 (15 test questions) | 7 / 45 | **0 / 45** |
| Off-topic question ("best pizza recipe") | answered from memory | **declined — no relevant source** |
| Top result on the right topic (6 test questions, full pipeline) | — | 6 / 6 (cosine 0.81–0.92) |

## 🔍 What I learned

- **Data quality mattered more than the model.** 16% of MedQuAD chunks were template text (link lists,
  empty symptom tables). The model learned to repeat them and retrieval returned them for unrelated diseases,
  which made the first deployment give the same generic answer again and again.
- **Fine-tuning helped most** (ROUGE-L +71% for 1.5B, +87% for 0.5B). Basic RAG helped the 1.5B model but
  not the 0.5B model, which tended to copy retrieved text.
- **Small models are not faithful to context.** The 0.5B model sometimes changed facts even when the right
  passage was retrieved (e.g. a wrong prevalence figure), because it was fine-tuned without passages in its
  prompts. The grounding check with an extractive fallback prevents these answers from being shown.
- **Word-overlap metrics do not measure medical truth** — ROUGE-L and BERTScore stay fairly high for an answer
  with a wrong fact. Faithfulness checks and manual review are needed.

**Next steps:** fine-tune with retrieved passages in the training prompts, evaluate faithfulness
(answer vs. sources), test larger models on a GPU host, and use a bigger evaluation set.

## 📁 Repository layout

```
app.py                     Streamlit chat app (deployed)
space/rag.py               cleaning, chunking, BM25, FAISS, hybrid retriever, prompt, grounding check
src/config.py              all settings (models, retrieval, generation, training)
src/inference.py           model loading, retrieval, streaming generation
src/data_loader.py         MedQuAD loading, cleaning, split, tokenization (answer-only loss)
src/chatbot.py             QLoRA setup, training, saving
src/main.py                command-line training:  python -m src.main
notebooks/
  MedAI_QLoRA_RAG_pipeline.ipynb   end-to-end training + evaluation (Kaggle)
  export_for_streamlit.ipynb       merge the 0.5B adapter and upload model + index
  rebuild_index_cell.py            rebuild the cleaned hybrid-RAG index and upload it
  run_1p5b_demo_cell.py            1.5B model + hybrid RAG on a Kaggle GPU with a public chat link
  compare_old_vs_new.py            basic vs. advanced retrieval comparison on real MedQuAD
requirements.txt           app dependencies (CPU)
requirements-train.txt     training dependencies (GPU)
```

## ▶️ Run it yourself

**App (CPU):**
```bash
pip install -r requirements.txt
streamlit run app.py
```

**1.5B model on a GPU (Kaggle):** new notebook → GPU T4 x2, Internet On → paste
[`notebooks/run_1p5b_demo_cell.py`](notebooks/run_1p5b_demo_cell.py) → Run. It answers 11 test questions,
then prints a public `gradio.live` link.

**Training:** open `notebooks/MedAI_QLoRA_RAG_pipeline.ipynb` on Kaggle (GPU T4) or run
`pip install -r requirements-train.txt && python -m src.main`.

## 🛠️ Tech stack

Python · PyTorch · Hugging Face Transformers · PEFT (QLoRA) · bitsandbytes · Sentence-Transformers ·
FAISS · BM25 · Cross-encoder re-ranking · Streamlit · Gradio · Kaggle

## ⚙️ Design notes

- **Loss on answers only:** prompt tokens are masked with `-100`, and Qwen's own pad token is kept so the model learns to stop.
- **Dynamic padding (512 cap)** instead of padding to 2,048 → 6.7× fewer tokens processed.
- **No test leakage in evaluation:** answers in the test split are excluded from the index used for evaluation.
- **Reciprocal Rank Fusion** combines dense and keyword rankings without comparing their raw scores.
- **Single-turn prompts:** previous answers are not fed back to the model, so they cannot be copied.
