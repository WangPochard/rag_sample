"""測試 RAG 查詢"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.rag_service import PgVectorRAGService

def main():
    print("🔄 初始化 RAG 服務...")
    rag = PgVectorRAGService()
    
    print("\n" + "="*60)
    
    questions = [
        "高血壓的定義是什麼?",
        "糖尿病的第一線藥物是什麼?",
        "老年患者的目標血壓是多少?",
    ]
    
    for q in questions:
        print(f"\n{'='*60}")
        print(f"❓ {q}")
        print("-"*60)
        
        result = rag.query(q)
        print(f"💬 {result['answer']}")
        print(f"\n📚 使用 {result['context_used']} 個參考")
    
    print("\n" + "="*60)
    
    # 統計
    stats = rag.get_stats()
    print(f"\n📊 知識庫: {stats['total_chunks']} 片段")

if __name__ == "__main__":
    main()