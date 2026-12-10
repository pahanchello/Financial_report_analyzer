"""
Модуль для получения эмбеддингов.
- Dense embeddings: через Ollama (nomic-embed-text)
- Sparse embeddings: через fastembed (BM25)
"""
import os
import requests
from typing import List
from fastembed import SparseTextEmbedding

_sparse_model = None

def _get_sparse_model():
    """Ленивая инициализация sparse модели"""
    global _sparse_model
    if _sparse_model is None:
        print("📥 Initializing sparse embedding model (BM25)...")
        _sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        print("✅ Sparse model ready")
    return _sparse_model

# ============================================================
# DENSE EMBEDDINGS (через Ollama)
# ============================================================

def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    
    response = requests.post(
        f"{host}/api/embed",
        json={"model": model, "input": texts},
        timeout=120
    )
    response.raise_for_status()
    return response.json()["embeddings"]

def get_embedding(text: str) -> List[float]:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    
    response = requests.post(
        f"{host}/api/embeddings",
        json={"model": model, "prompt": text},
        timeout=60
    )
    response.raise_for_status()
    return response.json()["embedding"]

# ============================================================
# SPARSE EMBEDDINGS (через fastembed BM25)
# ============================================================

def get_sparse_embedding(text: str) -> dict:
    model = _get_sparse_model()
    sparse_vector = list(model.passage_embed([text]))[0]
    
    indices = sparse_vector.indices.tolist() if hasattr(sparse_vector.indices, 'tolist') else list(sparse_vector.indices)
    values = sparse_vector.values.tolist() if hasattr(sparse_vector.values, 'tolist') else list(sparse_vector.values)
    
    return {"indices": indices, "values": values}

def get_sparse_embeddings_batch(texts: List[str]) -> List[dict]:
    model = _get_sparse_model()
    results = []
    for sparse_vector in model.passage_embed(texts):
        indices = sparse_vector.indices.tolist() if hasattr(sparse_vector.indices, 'tolist') else list(sparse_vector.indices)
        values = sparse_vector.values.tolist() if hasattr(sparse_vector.values, 'tolist') else list(sparse_vector.values)
        results.append({
            "indices": indices,
            "values": values
        })
    return results

def get_sparse_query_embedding(query: str) -> dict:
    model = _get_sparse_model()
    sparse_vector = list(model.query_embed([query]))[0]
    
    indices = sparse_vector.indices.tolist() if hasattr(sparse_vector.indices, 'tolist') else list(sparse_vector.indices)
    values = sparse_vector.values.tolist() if hasattr(sparse_vector.values, 'tolist') else list(sparse_vector.values)
    
    return {"indices": indices, "values": values}
