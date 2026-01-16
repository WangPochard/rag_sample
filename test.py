from app.rag_service import PgVectorRAGService

if __name__ == "__main__":
    # 測試
    rag = PgVectorRAGService()
    
    # 顯示統計
    stats = rag.get_stats()
    print(f"\n📊 知識庫統計: {stats}")
    
    # 測試查詢
    result = rag.query("心臟衰竭的治療方法有?")
    print(f"\n問題: 心臟衰竭的治療方法有?")
    print(f"\n回答:\n{result['answer']}")
    print(f"\n使用了 {result['context_used']} 個參考文件")