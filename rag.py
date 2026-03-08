#Phase 1
#Load the document - Nike Financial report 
#Chunk the document based on semantic search 
#create embeddings - use Ollama/Qwen model 
#Store in fiass Vector DB - use index method IndexFlatIP(768)
#Phase 2: 
#Create chatbot to ask query 
#create embedding of the query 
#Phase 3:
#use query embeddings to get top k similar content from vector DB
#augumentation - Add the retrieved context tp the LLM 
#Generate response

#Phase 1 RAG pipeline- Ingestion

import os
import requests
import faiss 
import pickle 
import numpy as np 
from pathlib import Path 

#CONFIG
PDF_PATH = Path("Nike_Financial_Report.pdf")
EMBEDDING_MODEL = "ollama/qwen:7b"
VECTOR_DB_PATH = Path("vector_db.pkl")
INDEX_METHOD = faiss.IndexFlatIP(768)
INDEX_PATH = Path("index.pkl")
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

#FUNCTIONS
def load_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as file:
        reader = pypdf.PdfReader(file)
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            text += f"Page {i+1}: {page_text}"
        return text

#Semantic chunking 
def semantic_chunking(text):
    #first split on section boundaries (heading, blank lines, etc.)
    #Then enforce max word count with overlap
    #return list of dicts  : {id, text, start_idx, end_idx} 

    #split on double newlines or page boundaries
    raw_Sections = [s.strip() for s in text.split("\n\n") if len(s.strip()) > 40]
    chunks = []
    chunk_id = 0
    buffer = ""
    buffer_words = 0

    for section in raw_Sections:
        #add to buffer if fits 
        words = section.split()
        if buffer_words + len(words) <= CHUNK_SIZE:
            buffer += "" section
            buffer_words += len(words)
        else:
            #save current buffer as chunk 
            if buffer.strip():
                chunks.append({"id": chunk_id, "text": buffer})
                chunk_id += 1
            #start new chunk with overlap from end of previous chunk
            overlap_text = "".join(buffer.split()[-CHUNK_OVERLAP:]) if overlap > 0 else ""
            buffer = overlap_text + section
            buffer_words = len(buffer.split())
    #add final buffer 
    if buffer.strip():
        chunks.append({"id": chunk_id, "text": buffer})
    print(f"Created {len(chunks)} semantic chunks")
    return chunks

#Create embeddings 
def embed_text(text: str, model: str = EMBEDDING_MODEL) -> np.ndarray:
    #Call ollama local embedding API for single text 
    response = requests.post(f"http://{EMBEDDING_MODEL}/api/embed", json={"prompt": text, "model": model}, timeout=30)
    response.raise_for_status()
    embedding = response.json()["embedding"]
    return np.array(embedding, dtype=np.float32)

def embed_chunks(chunks: list[dict]) -> list[np.ndarray]:
    #Create embeddings for all chunks in parallel
    print(f"Creating embeddings for {len(chunks)} chunks")
    vectors = []
    for i, chunk in enumerate(chunks):
        vec = embed_text(chunk["text"])
        #L2 normalize so IndexFlatIP works = cosine similarity
        vec = vec / (np.linalg.norm(vec) + 1e-10)
        vectors.append(vec)
        if (i + 1) % 20 == 0:
            print(f"Created {i+1} embeddings of {len(chunks)}")
    matrix = np.vstack(vectors)
    print(f"Created embedding matrix of shape {matrix.shape}")
    return matrix


#Build FAISS index
def build_faiss_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    """
    IndexFlatIP = Inner product index (dot product similarity)
    Since vectors are already L2 normalized, this is equivalent to cosine similarity
    Dimensions must match EMBED_DIMENSIONS(768)

    """
    dimensions = vectors.shape[1]
    assert dimensions == EMBED_DIMENSIONS, f"Expected {EMBED_DIMENSIONS} dimensions, got {dimensions}"

    index = faiss.IndexFlatIP(dimensions) #exact nearest neighbor search cosine similarity
    index.add(vectors)

    print(f"FAISS index built with {index.ntotal} vectors")
    return index

#Save index and vectors
def save_artifacts(index: faiss.IndexFlatIP, chunks: list[dict]):
    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"Saved artifacts to {INDEX_PATH} and {CHUNKS_PATH}")

#main function
if __name__ == "__main__":
    print("\n" + "="*55)
    print("RAG Pipeline - Ingestion")
    print("="*55 + "\n")

    #1. Load PDF
    print("1. Loading PDF...")
    raw_text = load_pdf(PDF_PATH)

    #2. Semantic chunking
    print("2. Semantic chunking...")
    chunks = semantic_chunking(raw_text)

    #3. Create embeddings
    print("3. Creating embeddings...")
    vectors = embed_chunks(chunks)

    #4. Build FAISS index
    print("4. Building FAISS index...")
    index = build_faiss_index(vectors)

    #5. Save artifact
    save_artifacts(index, chunks)

    print("Phase 1 completed successfully!")