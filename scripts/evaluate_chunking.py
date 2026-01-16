import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from app.rag_service import PgVectorRAGService
from app.config import get_settings
import json

settings = get_settings()

# 測試集:問題 + 預期關鍵字
TEST_CASES = [
    {
        "question": "高血壓的定義是什麼?",
        "keywords": ["140", "90", "mmHg", "收縮壓", "舒張壓"],
        "expected_source": "hypertension.txt"
    },
    {
        "question": "糖尿病患者合併高血壓要用什麼藥?",
        "keywords": ["ACEI", "ARB", "糖尿病"],
        "expected_source": "hypertension.txt"
    },
    {
        "question": "Metformin 的副作用?",
        "keywords": ["腸胃", "噁心", "腹瀉", "B12"],
        "expected_source": "diabetes.txt"
    },
    # ... 更多測試案例
]

def evaluate_chunk_params(chunk_size, chunk_overlap):
    """評估特定切分參數"""
    
    print(f"\n{'='*60}")
    print(f"測試參數: chunk_size={chunk_size}, overlap={chunk_overlap}")
    print(f"{'='*60}")
    
    # 1. 重建向量庫 (用新參數)
    # (這裡簡化,實際要重建資料庫)
    
    # 2. 測試每個問題
    rag = PgVectorRAGService()
    
    scores = {
        "retrieval_accuracy": 0,    # 檢索準確度
        "answer_relevance": 0,      # 答案相關性
        "keyword_coverage": 0,      # 關鍵字覆蓋率
        "avg_similarity": 0,        # 平均相似度
    }
    
    for test in TEST_CASES:
        result = rag.query(test["question"])
        
        # 評估 1: 檢索到正確來源
        sources = [doc['source'] for doc in result['source_documents']]
        if any(test['expected_source'] in s for s in sources):
            scores['retrieval_accuracy'] += 1
        
        # 評估 2: 關鍵字覆蓋
        answer = result['answer'].lower()
        matched = sum(1 for kw in test['keywords'] if kw.lower() in answer)
        scores['keyword_coverage'] += matched / len(test['keywords'])
        
        # 評估 3: 平均相似度
        similarities = [doc['similarity'] for doc in result['source_documents']]
        scores['avg_similarity'] += sum(similarities) / len(similarities)
    
    # 正規化分數
    n = len(TEST_CASES)
    scores = {k: v/n for k, v in scores.items()}
    
    # 綜合分數
    total_score = (
        scores['retrieval_accuracy'] * 0.4 +
        scores['keyword_coverage'] * 0.3 +
        scores['avg_similarity'] * 0.3
    )
    
    print(f"\n📊 評估結果:")
    print(f"   檢索準確度: {scores['retrieval_accuracy']:.2%}")
    print(f"   關鍵字覆蓋: {scores['keyword_coverage']:.2%}")
    print(f"   平均相似度: {scores['avg_similarity']:.3f}")
    print(f"   ✨ 綜合分數: {total_score:.3f}")
    
    return total_score, scores

def grid_search():
    """網格搜尋最佳參數"""
    
    # 參數範圍
    chunk_sizes = [400, 600, 800, 1000, 1200]
    overlap_ratios = [0.05, 0.1, 0.15, 0.2]  # overlap/chunk_size 比例
    
    results = []
    
    for chunk_size in chunk_sizes:
        for ratio in overlap_ratios:
            overlap = int(chunk_size * ratio)
            
            score, metrics = evaluate_chunk_params(chunk_size, overlap)
            
            results.append({
                'chunk_size': chunk_size,
                'overlap': overlap,
                'ratio': ratio,
                'score': score,
                'metrics': metrics
            })
    
    # 排序
    results.sort(key=lambda x: x['score'], reverse=True)
    
    print(f"\n{'='*60}")
    print("🏆 最佳參數:")
    print(f"{'='*60}")
    
    for i, r in enumerate(results[:3], 1):
        print(f"\n{i}. Chunk Size: {r['chunk_size']}, Overlap: {r['overlap']}")
        print(f"   綜合分數: {r['score']:.3f}")
        print(f"   檢索準確: {r['metrics']['retrieval_accuracy']:.2%}")
        print(f"   關鍵字覆蓋: {r['metrics']['keyword_coverage']:.2%}")
    
    # 儲存結果
    with open('chunk_optimization_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    return results

if __name__ == "__main__":
    results = grid_search()