# src/config.py
"""Central settings for MedAI. Every value can be overridden with an environment variable."""
import os

# ---- Models (downloaded from the Hugging Face Hub) -------------------------
MODEL_ID = os.getenv("MODEL_ID", "Sudheer2002/qwen2.5-0.5b-medquad-merged")   # LoRA already merged in
ADAPTER_ID = os.getenv("ADAPTER_ID", "") or None        # optional: base model + adapter instead (GPU/local)
INDEX_REPO = os.getenv("INDEX_REPO", "Sudheer2002/medquad-faiss-index")       # medquad.faiss + chunks.jsonl
USE_RERANKER = os.getenv("USE_RERANKER", "1") == "1"    # cross-encoder re-ranking (adds ~90 MB)

# ---- Retrieval -------------------------------------------------------------
TOP_K = 3              # passages given to the model
CANDIDATES = 30        # dense + BM25 candidates before fusion / re-ranking
MIN_DENSE = 0.40       # cosine floor: drop passages unrelated to the question
MIN_RERANK = -1.0      # cross-encoder floor (logit); below this a passage is treated as irrelevant
MAX_PER_SOURCE = 2     # at most 2 chunks from the same MedQuAD answer

# ---- Generation ------------------------------------------------------------
MAX_NEW_TOKENS = 220
TEMPERATURE = 0.3
TOP_P = 0.9
REPETITION_PENALTY = 1.15
NO_REPEAT_NGRAM = 4

# ---- Training (used by src/main.py) ----------------------------------------
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DATA_PATH = "data/medquad_clean.csv"   # optional local CSV; if missing, MedQuAD is downloaded from the HF Hub
MAX_LEN = 512
MAX_TRAIN_SAMPLES = 2000
N_VAL = 200

LORA_CONFIG = dict(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)

TRAINING_ARGUMENTS = dict(
    output_dir="qwen-medical-qlora",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=20,
    optim="paged_adamw_8bit",
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10,
    eval_strategy="steps", eval_steps=50,
    save_strategy="steps", save_steps=50, save_total_limit=2,
    report_to="none",
    disable_tqdm=True,
)
