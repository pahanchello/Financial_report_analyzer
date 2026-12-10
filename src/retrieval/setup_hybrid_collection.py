import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, SparseVectorParams

load_dotenv()

def setup_hybrid_collection():
    client = QdrantClient(
        host = os.getenv("QDRANT_HOST", "localhost"),
        port = int(os.getenv("QDRANT_PORT", 6333))
    )

    collection_name = os.getenv('QDRANT_COLLECTION', 'financial_reports_v2')

    try:
        client.delete_collection(collection_name)
        print(f' Deleted old collection: {collection_name}')

    except Exception:
        pass

    print(f'Creating hybryd collection : {collection_name}')
    client.create_collection(
        collection_name= collection_name,
        vectors_config={
            'dense': VectorParams(size = 768, distance = Distance.COSINE)
        },
        sparse_vectors_config={
            'sparse': SparseVectorParams()
        }
    )
    print('collection created!')
    print(f"   - Dense vectors: 768 dimensions (cosine similarity)")
    print(f"   - Sparse vectors: BM25 (keyword search)")

if __name__ == "__main__":
    setup_hybrid_collection()   