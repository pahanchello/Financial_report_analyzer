import os
import json
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
from qdrant_client.models import PointStruct, SparseVector

from .embeddings import get_embeddings_batch, get_embedding, get_sparse_embeddings_batch
from .vector_store import get_qdrant_client

load_dotenv()

def load_chunks(file_path: Path) -> list:
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)

def index_all_chunks():
    client = get_qdrant_client()
    collection_name = os.getenv("QDRANT_COLLECTION", "financial_reports_v2")
    
    collections = client.get_collections().collections
    if not any(col.name == collection_name for col in collections):
        print(f"Collection '{collection_name}' does not exist!")
        print("   Run: python src/retrieval/setup_hybrid_collection.py")
        return
    
    chunks_dir = Path("data/processed/chunks")
    chunk_files = list(chunks_dir.glob("*_chunks.json"))
    
    if not chunk_files:
        print("No chunk files found in data/processed/chunks")
        return
    
    all_points = []
    total_indexed = 0
    
    print("Starting hybrid indexing process...")
    for file_path in chunk_files:
        print(f" Processing {file_path.name}...")
        chunks = load_chunks(file_path)
        
        batch_size = 32
        for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
            batch = chunks[i:i+batch_size]
            texts = [chunk["text"] for chunk in batch]
            
            try:
                dense_embeddings = get_embeddings_batch(texts)
            except Exception as e:
                print(f"\n⚠️ Batch dense failed, falling back to single: {e}")
                dense_embeddings = [get_embedding(text) for text in texts]
            
            try:
                sparse_embeddings = get_sparse_embeddings_batch(texts)
            except Exception as e:
                print(f"\n⚠️ Batch sparse failed: {e}")
                raise
            
            for j, chunk in enumerate(batch):
                sparse_vec = sparse_embeddings[j]
                
                # Безопасное извлечение данных
                if isinstance(sparse_vec, dict):
                    indices = sparse_vec["indices"]
                    values = sparse_vec["values"]
                else:
                    ind = getattr(sparse_vec, 'indices', None)
                    val = getattr(sparse_vec, 'values', None)
                    indices = ind.tolist() if hasattr(ind, 'tolist') else list(ind) if ind else []
                    values = val.tolist() if hasattr(val, 'tolist') else list(val) if val else []
                
                # ИСПРАВЛЕНИЕ: передаем словарь напрямую в vector, без VectorStruct
                point = PointStruct(
                    id=chunk["chunk_id"],
                    vector={
                        "dense": dense_embeddings[j],
                        "sparse": SparseVector(indices=indices, values=values)
                    },
                    payload={
                        "text": chunk["text"],
                        "ticker": chunk["metadata"]["ticker"],
                        "fiscal_year": chunk["metadata"]["fiscal_year"],
                        "period_end": chunk["metadata"]["period_end"],
                        "form_type": chunk["metadata"]["form_type"],
                        "item_id": chunk["metadata"]["item_id"],
                        "section_title": chunk["metadata"]["section_title"],
                        "chunk_index": chunk["metadata"]["chunk_index"],
                        "source_filename": chunk["metadata"]["source_filename"],
                        "sentiment": chunk["metadata"].get("sentiment", "neutral"),
                        "sentiment_confidence": chunk["metadata"].get("sentiment_confidence", 0.0),

                    }
                )
                all_points.append(point)
                
            if len(all_points) >= 100:
                client.upsert(collection_name=collection_name, points=all_points)
                total_indexed += len(all_points)
                all_points = []
                
    if all_points:
        client.upsert(collection_name=collection_name, points=all_points)
        total_indexed += len(all_points)
        
    count = client.count(collection_name=collection_name).count
    print(f"Hybrid indexing complete! Total points in collection: {count}")

if __name__ == "__main__":
    index_all_chunks()