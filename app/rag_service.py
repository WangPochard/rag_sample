from typing import List, Dict
from sqlalchemy import text
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

try:
    # 當作為模組導入時 (from app.rag_service import ...)
    from .database import SessionLocal
    from .config import get_settings
    from .logger import logger
except ImportError:
    # 當直接執行時 (python app/rag_service.py)
    from database import SessionLocal
    from config import get_settings
    from logger import logger

settings = get_settings()


class PgVectorRAGService:
    """PostgreSQL + pgvector RAG 服務"""
    
    def __init__(self):
        logger.info("🔄 初始化 RAG 服務...")
        
        # Embedding 模型
        self.embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url
        )
        
        # LLM
        self.llm = Ollama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0.1
        )
        
        logger.info(f"✅ Embedding: {settings.embedding_model}")
        logger.info(f"✅ LLM: {settings.ollama_model}")
        logger.info("✅ RAG 服務初始化完成")
    
    def similarity_search(self, query: str, k: int = None, threshold: float = 0) -> List[Dict]:
        """
        向量相似度搜尋
        
        Args:
            query: 查詢文字
            k: 返回數量
            threshold: 相似度閾值 (0-1)
        
        Returns:
            List[Dict]: 相關文件列表
        """
        if k is None:
            k = settings.top_k
        
        logger.info(f"🔍 搜尋: {query[:50]}...")
        
        # 1. 生成查詢向量
        query_embedding = self.embeddings.embed_query(query)
        logger.info(f"   向量維度: {len(query_embedding)}")
        
        # 2. 搜尋相似向量
        db = SessionLocal()
        try:
            query_embedding_str = '[' + ','.join(map(str, query_embedding)) + ']'

            logger.info(f"向量: {query_embedding_str[:5]}...")

            db_script = text("""
                SELECT 
                    de.chunk_content,
                    d.source,
                    d.doc_metadata,
                    1 - (de.embedding <=> CAST(:query_embedding AS vector)) as similarity
                FROM document_embeddings de
                JOIN documents d ON de.document_id = d.id
                WHERE 1 - (de.embedding <=> CAST(:query_embedding AS vector)) > :threshold
                ORDER BY de.embedding <=> CAST(:query_embedding AS vector)
                LIMIT :k
            """)

            params = {
                "query_embedding": query_embedding_str,
                "threshold": threshold,
                "k": k
            }

            results = db.execute(db_script, params).fetchall()
            
            docs = [{
                "content": row[0],
                "source": row[1],
                "metadata": row[2],
                "similarity": float(row[3])} for row in results]
            
            if docs:
                avg_sim = sum(d['similarity'] for d in docs) / len(docs)
                logger.info(f"✅ 找到 {len(docs)} 個相關文件")
                logger.info(f"   平均相似度: {avg_sim:.3f}")
                logger.info(f"   最高相似度: {docs[0]['similarity']:.3f}")
            else:
                logger.warning("⚠️  沒有找到相關文件")
            
            return docs
            
        except Exception as e:
            logger.error(f"❌ 搜尋失敗: {e}")
            raise
        finally:
            db.close()
    
    def query(self, question: str, patient_context: str = "", k: int = None) -> Dict:
        """
        RAG 查詢
        
        Args:
            question: 使用者問題
            patient_context: 病患資訊 (可選)
            k: 檢索數量
        
        Returns:
            Dict: {
                "answer": 答案,
                "source_documents": 來源文件,
                "context_used": 使用的文件數量
            }
        """
        logger.info(f"❓ 問題: {question}")
        
        try:
            # 1. 檢索相關文件
            relevant_docs = self.similarity_search(question, k=k)
            
            if not relevant_docs:
                logger.warning("⚠️  無相關文件,返回預設回答")
                return {
                    "answer": "抱歉,我在知識庫中找不到相關資訊。請嘗試換個方式提問,或諮詢專業醫療人員。",
                    "source_documents": [],
                    "context_used": 0
                }
            
            # 2. 組合 context
            context = "\n\n".join([
                f"【參考文件 {i+1}】(相似度: {doc['similarity']:.2f})\n{doc['content']}"
                for i, doc in enumerate(relevant_docs)
            ])
            
            # 3. 建立 Prompt
            prompt = f"""你是一位專業的醫療助理。請根據以下參考資料回答問題。

                【參考資料】
                {context}
                """
            
            if patient_context:
                prompt += f"""
                    【病患資訊】
                    {patient_context}
                    """
            
            prompt += f"""
                【問題】
                {question}

                【回答要求】
                1. 根據參考資料提供準確、專業的回答
                2. 如果資料不足以回答問題,請誠實說明
                3. 使用繁體中文回答
                4. 保持專業但易懂的語氣

                【回答】
                """
            
            # 4. LLM 生成答案
            logger.info("🤖 LLM 生成答案...")
            answer = self.llm.invoke(prompt)
            
            logger.info("✅ 答案生成完成")
            logger.debug(f"   答案長度: {len(answer)} 字")
            
            return {
                "answer": answer,
                "source_documents": relevant_docs,
                "context_used": len(relevant_docs)
            }
            
        except Exception as e:
            logger.error(f"❌ 查詢失敗: {e}", exc_info=True)
            return {
                "answer": f"系統錯誤: {str(e)}",
                "source_documents": [],
                "context_used": 0
            }
    
    def get_stats(self) -> Dict:
        """取得資料庫統計"""
        db = SessionLocal()
        try:
            result = db.execute(
                text("""
                    SELECT 
                        COUNT(DISTINCT d.id) as total_documents,
                        COUNT(de.id) as total_chunks,
                        COUNT(DISTINCT d.source) as unique_sources
                    FROM documents d
                    LEFT JOIN document_embeddings de ON d.id = de.document_id
                """)
            ).fetchone()
            
            return {
                "total_documents": result[0],
                "total_chunks": result[1],
                "unique_sources": result[2]
            }
        finally:
            db.close()

