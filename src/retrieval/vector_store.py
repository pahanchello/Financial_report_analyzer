import os
from functools import lru_cache
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, SparseVectorParams

@lru_cache(maxsize = 1)
def get_qdrant_client(maxsize = 1):
    host = os.getenv("QDRANT_HOST", "localhost")
    port = int(os.getenv("QDRANT_PORT", 6333))
    api_key = os.getenv("QDRANT_API_KEY", None)

    return QdrantClient(host = host, port = port, api_key = api_key)

def create_hybrid_collection(client:QdrantClient, collection_name:str):
    collections = client.get_collections().collections
    if any(col.name == collection_name for cols in collections):
        print(f"{collection_name} already exists"
        return
    print(f"creating hybrid collection: {collection_name}"
    client.create_collection(
        collection_name = collection_name,
        vectors_config = {
            "dense": VectorParams(size = 768, distance = Distance.COSINE)
        },
        sparse_vectors_config = {
            "sparse": SparseVectorParams()
        }
    )
    print(f"Collection '{collection_name}' created succesfullt with hybrid search"

create_collection = create_hybrid_collection    
