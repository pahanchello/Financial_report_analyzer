import os
from typing import List, Dict
from dotenv import load_dotenv
from qdrant_client.models import (
    Filter, FieldCondition, MatchValue, 
    SparseVector, NamedSparseVector
)

from .embeddings import get_embedding, get_sparse_query_embedding
from .vector_store import get_qdrant_client

load_dotenv()

def reciprocal_rank_fusion(results_list: List[List], k: int = 60) -> List[Dict]:
    fused_scores = {}
    
    for results in results_list:
        for rank, hit in enumerate(results):
            chunk_id = hit.id
            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = {
                    "score": 0,
                    "payload": hit.payload,
                    "hit": hit
                }
            fused_scores[chunk_id]["score"] += 1 / (k + rank + 1)
    
    sorted_results = sorted(
        fused_scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )
    
    return sorted_results

def search_chunks(
    query: str, 
    top_k: int = 5, 
    ticker_filter: str = None,
    year_filter: int = None,
    sentiment_filter: str = None,
    use_hybrid: bool = True
) -> List[Dict]:
    
    client = get_qdrant_client()
    collection_name = os.getenv("QDRANT_COLLECTION", "financial_reports_v2")
    
    must_conditions = []
    if ticker_filter:
        must_conditions.append(
            FieldCondition(key="ticker", match=MatchValue(value=ticker_filter.upper()))
        )
    if year_filter:
        must_conditions.append(
            FieldCondition(key="fiscal_year", match=MatchValue(value=year_filter))
        )
    if sentiment_filter:
        must_conditions.append(
            FieldCondition(key = 'sentiment', match=MatchValue(value=sentiment_filter))
        )    
    
    search_filter = Filter(must=must_conditions) if must_conditions else None
    search_limit = top_k * 2 if use_hybrid else top_k
    if use_hybrid:
        print(f"Hybrid search for: '{query}'")
        
        print("  Dense vector search...")
        dense_vector = get_embedding(query)
        dense_results = client.search(
            collection_name=collection_name,
            query_vector=("dense", dense_vector),
            query_filter=search_filter,
            limit=search_limit
            with_payload=True,
            with_vectors = False
        )
        
        print("   → Sparse vector search (BM25)...")
        sparse_vector_dict = get_sparse_query_embedding(query)
        
        sparse_query_vector = NamedSparseVector(
            name="sparse",
            vector=SparseVector(
                indices=sparse_vector_dict["indices"],
                values=sparse_vector_dict["values"]
            )
        )
        
        sparse_results = client.search(
            collection_name=collection_name,
            query_vector=sparse_query_vector,
            query_filter=search_filter,
            limit=top_k * 2,
            with_payload=True,
            with vectors = False
        )
        
        print("   → Fusing results...")
        fused = reciprocal_rank_fusion([dense_results, sparse_results])
        results = fused[:top_k]
        
        formatted_results = []
        for item in results:
            hit = item["hit"]
            payload = hit.payload
            formatted_results.append({
                "score": round(item["score"], 4),
                "ticker": payload.get("ticker"),
                "fiscal_year": payload.get("fiscal_year"),
                "item_id": payload.get("item_id"),
                "section_title": payload.get("section_title"),
                "text": payload.get("text", "")
            })
        
        return formatted_results
        
    else:
        print(f" Dense-only search for: '{query}'")
        query_vector = get_embedding(query)
        
        results = client.search(
            collection_name=collection_name,
            query_vector=("dense", query_vector),
            query_filter=search_filter,
            limit=top_k,
            with_payload=True,
            with_vectors = False
        )
        
        formatted_results = []
        for hit in results:
            payload = hit.payload
            formatted_results.append({
                "score": round(hit.score, 4),
                "ticker": payload.get("ticker"),
                "fiscal_year": payload.get("fiscal_year"),
                "item_id": payload.get("item_id"),
                "section_title": payload.get("section_title"),
                "text": payload.get("text", "")
            })
        
        return formatted_results

def print_search_results(results: List[Dict]):
    print("\n" + "="*80)
    print(f"RESULTS FOUND: {len(results)}")
    print("="*80)
    
    for i, res in enumerate(results, 1):
        print(f"\n[{i}] Score: {res['score']:.4f} | Ticker: {res['ticker']} ({res['fiscal_year']}) | Item: {res['item_id']}")
        print(f"    Section: {res['section_title']}")
        print(f"    Snippet: {res['text'][:300]}")
        print("-" * 80)

def main():
    test_queries = [
        {
            "query": "What was Apple's iPhone net sales in 2026?",
            "ticker": "AAPL",
            "year": 2026,
            "use_hybrid": True
        },
        {
            "query": "What was Apple's iPhone net sales in 2026?",
            "ticker": "AAPL",
            "year": 2026,
            "use_hybrid": False  
        },
        {
            "query": "How did tariffs impact the supply chain?",
            "ticker": "AAPL",
            "year": 2026,
            "use_hybrid": True
        },
        {
            "query":"What are the main risks?",
            "ticker": "AAPL",
            "year":2026,
            "sentiment_filter":"negative",  
            "use_hybrid": True
        }
    ]
    
    for test in test_queries:
        print(f"\n{'='*80}")
        print(f"QUERY: '{test['query']}'")
        print(f"   (filter: {test['ticker']}, {test['year']}, Hybrid: {test['use_hybrid']})")
        print(f"{'='*80}")
            
        results = search_chunks(
            query=test['query'],
            top_k=3,
            ticker_filter=test.get('ticker'),
            year_filter=test.get('year'),
            sentiment_filter=test.get('sentiment_filter'),
            use_hybrid=test.get('use_hybrid', True)
        )
        
        print_search_results(results)

if __name__ == "__main__":
    main()
