from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from contextlib import contextmanager
try:
    from .config import get_settings
    from .logger import logger
except ImportError:
    from config import get_settings
    from logger import logger

settings = get_settings()

# 建立引擎
engine = create_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,  # 連線前檢查
    pool_size=5,
    max_overflow=10
)

# Session factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for models
Base = declarative_base()

def get_db():
    """
    FastAPI 依賴注入用
    
    使用方式:
    @app.get("/items")
    def read_items(db: Session = Depends(get_db)):
        ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@contextmanager
def get_db_context():
    """
    Context manager 用
    
    使用方式:
    with get_db_context() as db:
        db.query(...)
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()