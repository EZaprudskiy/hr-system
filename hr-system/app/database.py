import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# Загрузка .env из корня проекта
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Подключение к PostgreSQL. Схема hr_schema.
# Обязательно задайте DATABASE_URL в .env или переменных окружения.
DATABASE_URL = os.getenv("DATABASE_URL", "")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL не задан. Создайте .env (см. README.md)")

# connect_timeout=5 — быстрый fail при недоступной БД
_url = DATABASE_URL + ("&" if "?" in DATABASE_URL else "?") + "connect_timeout=5"
engine = create_engine(_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
