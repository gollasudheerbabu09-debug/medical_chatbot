# src/inference.py
"""Model loading, hybrid retrieval and generation for the MedAI app."""
import threading

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from space import rag
from . import config as C


# ---------------------------------------------------------------- loading
def load_inference_model():
    """Fine-tuned Qwen + tokenizer (bf16 on CPU, fp16 on GPU)."""
    use_gpu = torch.cuda.is_available()
    dtype = torch.float16 if use_gpu else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(C.ADAPTER_ID or C.MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(C.MODEL_ID, dtype=dtype, low_cpu_mem_usage=True)
    if C.ADAPTER_ID:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, C.ADAPTER_ID).merge_and_unload()
    if use_gpu:
        model.to("cuda")
    model.eval()
    return model, tokenizer


def load_retriever():
    """Download the index from the Hub and build the hybrid (FAISS + BM25 + re-ranker) retriever."""
    index_dir = snapshot_download(C.INDEX_REPO, repo_type="dataset")
    reranker = rag.load_reranker(device="cpu") if C.USE_RERANKER else None
    return rag.HybridRetriever(index_dir, embedder=rag.load_embedder(device="cpu"), reranker=reranker)


# ---------------------------------------------------------------- retrieval
def retrieval_query(question, previous_question=None):
    """Short follow-ups ("what about treatment?") are searched together with the previous question."""
    if previous_question and len(question.split()) <= 5:
        return f"{previous_question} {question}"
    return question


def retrieve(retriever, query, top_k=C.TOP_K):
    return retriever.search(query, k=top_k, candidates=C.CANDIDATES, min_dense=C.MIN_DENSE,
                            min_rerank=C.MIN_RERANK, max_per_source=C.MAX_PER_SOURCE)


# ---------------------------------------------------------------- generation
def stream_response(model, tokenizer, messages, max_new_tokens=C.MAX_NEW_TOKENS, temperature=C.TEMPERATURE):
    """Yield the answer piece by piece (for st.write_stream)."""
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=600)
    kwargs = dict(**inputs, streamer=streamer, max_new_tokens=int(max_new_tokens),
                  repetition_penalty=C.REPETITION_PENALTY, no_repeat_ngram_size=C.NO_REPEAT_NGRAM,
                  pad_token_id=tokenizer.pad_token_id)
    if temperature > 0:
        kwargs.update(do_sample=True, temperature=float(temperature), top_p=C.TOP_P)
    else:
        kwargs.update(do_sample=False)
    threading.Thread(target=model.generate, kwargs=kwargs, daemon=True).start()
    yield from streamer


def answer_question(model, tokenizer, retriever, question, previous_question=None, previous_answer=None,
                    use_rag=True, top_k=C.TOP_K, max_new_tokens=C.MAX_NEW_TOKENS, temperature=C.TEMPERATURE):
    """Non-streaming helper (scripts / tests). Returns (answer, contexts, used_fallback)."""
    contexts = retrieve(retriever, retrieval_query(question, previous_question), top_k) if use_rag else []
    messages = rag.build_messages(question, contexts)                 # single turn, as in training
    answer = "".join(stream_response(model, tokenizer, messages, max_new_tokens, temperature)).strip()
    if contexts and rag.is_generic_answer(answer, previous_answer):
        return rag.extractive_answer(contexts), contexts, True
    return answer, contexts, False
