#RAG pipeline retrieval and generation 

"""
Steps : 
Phase 2:Accept user query - embed it 
Phase 3: FAISS top k retrieval -> argument prompt -> QWEN llm -> repsonse
"""

import os
import pickle
import requests
import faiss
import numpy as np 
import textwrap

#CONFIG
INDEX_PATH = ""
CHUNK_PATH = ""
embed_model = ""
llm_model = ""
top_k = 5
MAX_CONTEXT = 3000

#First load artifacts 
def load_artifacts():
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNK_PATH, "rb") as f:
        chunks = pickle.load(f)
    print(f"[INFO] Loaded faiss index")
    return index, chunks

#Phase 2 embed the query 
def embed_query(query: str) -> np.ndarray:
    """
    Embed the user query using the same model as ingestion
    Critical: mismatch models = meaningless similarity scores
    """
    response = requests.post(f"{OLLAMA_URL}/api/embeddings", json = {"model" = embed_model, "prompt": query}, timeout = 30)
    response.raise_for_status()
    vec = np.array(response.json()["embedding"], dtype=np.float32)

    #L2 normalize to match how chunks were stored 
    vec = vec / (np.linalg.norm(vec) + 1e - 10)
    return vec.reshape(1, -1) #faiss expects (1, dim)


