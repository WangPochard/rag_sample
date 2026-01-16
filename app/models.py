from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship
from pgvector.sqlalchemy import Vector
from datetime import datetime
try:
    from .database import Base
    from .config import get_settings
except ImportError:
    from database import Base
    from config import get_settings

settings = get_settings()

class Document(Base):
    """文件表"""
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    content = Column(Text, nullable=False, comment="文件內容")
    doc_metadata = Column(JSON, comment="元資料")  # ← 改這裡!
    source = Column(String(500), comment="來源")
    created_at = Column(DateTime, default=datetime.utcnow, comment="建立時間")
    
    # 關聯
    embeddings = relationship(
        "DocumentEmbedding",
        back_populates="document",
        cascade="all, delete-orphan"
    )
    
    def __repr__(self):
        return f"<Document(id={self.id}, source={self.source})>"


class DocumentEmbedding(Base):
    """向量表"""
    __tablename__ = "document_embeddings"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        comment="文件ID"
    )
    chunk_index = Column(Integer, nullable=False, comment="片段索引")
    chunk_content = Column(Text, nullable=False, comment="片段內容")
    embedding = Column(
        Vector(settings.embedding_dimension),
        comment="向量"
    )
    created_at = Column(DateTime, default=datetime.utcnow, comment="建立時間")
    
    # 關聯
    document = relationship("Document", back_populates="embeddings")
    
    def __repr__(self):
        return f"<Embedding(id={self.id}, doc_id={self.document_id})>"