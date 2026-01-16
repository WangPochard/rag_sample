"""
建立向量資料庫
- 讀取文件
- 切分文本
- 生成向量
- 儲存到 PostgreSQL
"""

import sys
from pathlib import Path
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from sqlalchemy import text

from app.database import get_db_context
from app.models import Document, DocumentEmbedding
from app.config import get_settings
from app.logger import logger

settings = get_settings()

def build_vectorstore(data_path: str = "./data/documents"):
    """建立向量資料庫"""
    
    logger.info("=" * 60)
    logger.info("開始建立向量資料庫")
    logger.info("=" * 60)
    logger.info(f"📂 資料路徑: {data_path}")
    logger.info(f"🧮 Embedding: {settings.embedding_model}")
    logger.info(f"🤖 LLM: {settings.ollama_model}")
    logger.info(f"📏 Chunk Size: {settings.chunk_size}")
    
    try:
        # 1. 載入文件
        logger.info("\n📚 載入文件...")
        loader = DirectoryLoader(
            data_path,
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={'encoding': 'utf-8'},
            show_progress=True
        )
        documents = loader.load()
        logger.info(f"✅ 載入 {len(documents)} 個文件")
        
        if not documents:
            logger.warning("⚠️  沒有找到任何文件!")
            return
        
        # 2. 切分
        logger.info("\n✂️  切分文本...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", "。", ".", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        logger.info(f"✅ 切分成 {len(chunks)} 個片段")
        
        # 3. 初始化 Embedding
        logger.info(f"\n🧮 初始化 Embedding: {settings.embedding_model}...")
        embeddings = OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url
        )
        
        # 測試
        test_vector = embeddings.embed_query("測試")
        logger.info(f"✅ 向量維度: {len(test_vector)}")
        
        # 4. 儲存
        logger.info("\n💾 儲存到資料庫...")
        
        with get_db_context() as db:
            for i, chunk in enumerate(chunks, 1):
                # 儲存文件
                doc = Document(
                    content=chunk.page_content,
                    doc_metadata=chunk.metadata,  # ← 改這裡!
                    source=chunk.metadata.get('source', 'unknown')
                )
                db.add(doc)
                db.flush()
                
                # 生成向量
                vector = embeddings.embed_query(chunk.page_content)
                
                # 儲存向量
                emb = DocumentEmbedding(
                    document_id=doc.id,
                    chunk_index=i-1,
                    chunk_content=chunk.page_content,
                    embedding=vector
                )
                db.add(emb)
                
                if i % 5 == 0:
                    db.commit()
                    logger.info(f"   處理進度: {i}/{len(chunks)}")
            
            db.commit()
        
        logger.info(f"✅ 成功儲存 {len(chunks)} 個片段")
        
        # 5. 統計
        logger.info("\n📊 統計資訊:")
        with get_db_context() as db:
            stats = db.execute(text("""
                SELECT 
                    COUNT(DISTINCT d.id) as docs,
                    COUNT(de.id) as chunks,
                    COUNT(DISTINCT d.source) as sources
                FROM documents d
                LEFT JOIN document_embeddings de ON d.id = de.document_id
            """)).fetchone()
            
            logger.info(f"   總文件: {stats[0]}")
            logger.info(f"   總片段: {stats[1]}")
            logger.info(f"   來源數: {stats[2]}")
        
        logger.info("\n✅ 完成!")
        
    except Exception as e:
        logger.error(f"\n❌ 建立失敗: {e}")
        raise

if __name__ == "__main__":
    build_vectorstore()