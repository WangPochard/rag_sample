from app.rag_service import PgVectorRAGService
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy
)
from datasets import Dataset

def evaluate_with_ragas(chunk_size, overlap):
    """用 RAGAS 框架評估"""
    
    # 準備測試資料
    test_data = {
        "question": [
            "高血壓的定義?",
            "糖尿病第一線藥物?",
            # ...
        ],
        "ground_truth": [
            "收縮壓≥140mmHg或舒張壓≥90mmHg",
            "Metformin",
            # ...
        ]
    }
    
    # 用 RAG 系統生成答案
    rag = PgVectorRAGService()
    
    answers = []
    contexts = []
    
    for q in test_data["question"]:
        result = rag.query(q)
        answers.append(result['answer'])
        contexts.append([doc['content'] for doc in result['source_documents']])
    
    test_data["answer"] = answers
    test_data["contexts"] = contexts
    
    # 評估
    dataset = Dataset.from_dict(test_data)
    
    scores = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy
        ]
    )
    
    print(f"\n參數: chunk_size={chunk_size}, overlap={overlap}")
    print(f"RAGAS 分數:")
    for metric, score in scores.items():
        print(f"  {metric}: {score:.3f}")
    
    return scores