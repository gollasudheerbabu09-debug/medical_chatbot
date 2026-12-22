# ===== Kaggle: rebuild the cleaned RAG index and upload it (≈10 min, no training) =====
# Settings: Accelerator GPU T4 x2, Internet On, Add-ons -> Secrets -> HF_TOKEN ticked. Click ▶ Run.
!pip uninstall -y torchao
!pip install -q -U sentence-transformers faiss-cpu datasets huggingface_hub scikit-learn
!rm -rf medical_chatbot && git clone -q https://github.com/gollasudheerbabu09-debug/medical_chatbot.git

import os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
sys.path.insert(0, "medical_chatbot/space")
import rag
from huggingface_hub import login, HfApi
from kaggle_secrets import UserSecretsClient
login(token=UserSecretsClient().get_secret("HF_TOKEN"))

INDEX_REPO = "Sudheer2002/medquad-faiss-index"
INDEX_DIR = "rag_index"

# 1) clean: drop resource-list answers, strip template sentences, drop very short answers, de-duplicate
df = rag.clean_df(rag.load_medquad(), verbose=True)

# 2) for the deployed app, index ALL cleaned answers (evaluation runs keep excluding the test split)
chunks = rag.build_chunks(df)
print("chunks:", len(chunks))

# 3) dense vectors + FAISS (BM25 is rebuilt by the app from chunks.jsonl at start-up)
rag.build_index(chunks, rag.load_embedder(device="cuda"), INDEX_DIR)

# 4) sanity check with the full hybrid pipeline
retriever = rag.HybridRetriever(INDEX_DIR, embedder=rag.load_embedder(device="cuda"),
                                reranker=rag.load_reranker(device="cuda"))
for q in ["What are the symptoms of iron deficiency anemia?", "How is type 2 diabetes treated?",
          "Is cystic fibrosis inherited?", "What causes glaucoma?", "best pizza recipe"]:
    hits = retriever.search(q, k=3)
    print(f"\nQ: {q}")
    for h in hits:
        print(f"   {h['score']:+.2f} | cos {h['dense']:.2f} | {h['source_question']}")
    if not hits:
        print("   (no relevant passage — correctly rejected)")

# 5) upload (overwrites the old index in the same dataset repo)
api = HfApi()
api.create_repo(INDEX_REPO, repo_type="dataset", exist_ok=True)
api.upload_folder(folder_path=INDEX_DIR, repo_id=INDEX_REPO, repo_type="dataset",
                  commit_message="Cleaned MedQuAD, sentence-aware chunks")
print("\nUploaded:", "https://huggingface.co/datasets/" + INDEX_REPO)
