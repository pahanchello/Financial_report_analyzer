import json
import torch
from pathlib import Path
from typing import List, Dict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

class FinancialSentimentalAnalyzer:

    def __init__(self, model_name: str = 'ProsusAI/finbert'):
        print(f'Loadding FinBERT model:{model_name}')
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f'using device{{self.device}}')

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.labels = ['positive', 'negative', 'neutral']
        print('model loaded successfully')

    def analyze_single(self, text:str) -> Dict:
       return self.analyze_bathc([text])[0]

    def analyze_batch(self, texts:List[str], batch_size: int = 16) -> List:
        results = []

        for i in tqdm(range(0, len(texts), batch_size), desc = 'Analyzing sentiment'):
            batch = texts[i:i + batch_size]

            inputs = self.tokenizer(
                batch, 
                return_tensors = 'pt',
                truncation = True,
                max_length = 512,
                padding = True
            )        
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim = 1).cpu().numpy()

            for prob_row in probs:
                result = {label: float(p) for label, p in zip(self.labels, prob_row)}
                result['dominant'] = max(result, key = result.get)
                result['confidence'] = result[result['dominant']]
                results.append(result)

        return results

def enrich_chunks_with_sentiment():
    chunks_dir = Path('data/processed/chunks')
    chunk_files = sorted(chunks_dir.glob('*_chunks.json'))

    if not chunk_files:
        print('no chunk files found')
        return

    analyzer = FinancialSentimentalAnalyzer()

    for chunk_file in chunk_files:
        print('=' * 50)
        print(f'Processing {chunk_file.name}..')
        print('=' * 50)

        with chunk_file.open('r', encoding = 'utf-8') as f:
            chunks = json.load(f)

        texts = [chunk['text'] for chunk in chunks]
        sentiments = analyzer.analyze_batch(texts, batch_size=16)

        for chunk, sentiment in zip(chunks, sentiments):
            chunk['metadata']['sentiment'] = sentiment['dominant']
            chunk['metadata']['sentiment_score'] = {
                'positve': round(sentiment['positive'], 4),
                'negative': round(sentiment['negative'], 4),
                'neutral': round(sentiment['neutral'], 4),
            }
            chunk['metadata']['sentiment_confidence'] = round(sentiment['confidence'], 4)

        with chunk_file.open('w', encoding='utf-8') as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        sentiment_counts = {}
        for chunk in chunks:
            s = chunk['metadata']['sentiment']
            sentiment_counts[s] = sentiment_counts.get(s, 0) + 1

        print(f'sentiment distribution for {chunk_file.name}:')
        for sentiment, count in sorted(sentiment_counts.items()):
            pct = count / len(chunks) * 100
            print(f' {sentiment:10}: {count:4} ({pct:5.1f}%)')
    print('All chunks enriched with sentiment')

if __name__ == '__main__':
    enrich_chunks_with_sentiment()                        