import os
import json
import numpy as np

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL=os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

def cosine_similarity(query_vector, chunk_vector):
    dot = np.dot(query_vector, chunk_vector)
    norm_query = np.linalg.norm(query_vector)
    norm_chunk = np.linalg.norm(chunk_vector)
    return dot / (norm_query * norm_chunk)

def get_embeddings(text):
    response = client.embeddings.create(
        model = EMBED_MODEL,
        input = text
    )
    return response.data[0].embedding

def add_embeddings(chunks):
    for chunk in chunks:
        text = chunk["text"]
        vector = get_embeddings(text)
        chunk["vector"] = vector
    return chunks

def load_documents(folder = KB_FOLDER):
    documents = []

    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "source": filename,
                "text": f.read()
            })
    return documents

def chunk_document(document):
    chunks = []
    chunk_id = 0
    for part in document["text"].split("\n\n"):
        part = part.strip()
        if part:
            chunks.append({
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": part
            })
            chunk_id += 1
    return chunks

def create_chunks():
    chunks = []
    documents = load_documents(KB_FOLDER)
    for document in documents:
        chunks.extend(chunk_document(document))
    return chunks

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w" , encoding="utf-8") as f:
        json.dump(chunks, f, indent = 4)

def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def load_chunks():
    if os.path.exists(VECTOR_STORE_FILE):
        chunks = load_vector_store()
        print(f"Loaded {len(chunks)} chunks from the {VECTOR_STORE_FILE}")
    else:
        chunks = create_chunks()
        chunks = add_embeddings(chunks)
        save_vector_store(chunks)
        print(f"Created and embedded {len(chunks)} chunks and saved to {VECTOR_STORE_FILE}")
    return chunks

chunks = load_chunks()

def search(query, top_k = 3):
    results = []
    query_vector = get_embeddings(query)

    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "score": float(score),
            "source": chunk["source"],
            "text": chunk["text"],
            "chunk_id": chunk["chunk_id"],
            "size": len(chunk["text"])
        })
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]