from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base
import enum

SCHEMA = "hr_schema"


class UserRole(str, enum.Enum):
    ADMIN = "admin"
    HR = "hr"


class User(Base):
    __tablename__ = "users"
    __table_args__ = {"schema": SCHEMA}

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    role = Column(String, default=UserRole.HR.value)
    auth_token = Column(String, nullable=True)  # для "Запомнить меня"

    vacancies = relationship("Vacancy", back_populates="owner")

    def __repr__(self):
        return f"<User(username={self.username}, role={self.role})>"


class Vacancy(Base):
    __tablename__ = "vacancies"
    __table_args__ = {"schema": SCHEMA}

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, nullable=False)
    owner_id = Column(Integer, ForeignKey(f"{SCHEMA}.users.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    profile_criteria_json = Column(JSONB, nullable=True)

    owner = relationship("User", back_populates="vacancies")
    candidates = relationship("Candidate", back_populates="vacancy", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Vacancy(title={self.title})>"


class Candidate(Base):
    __tablename__ = "candidates"
    __table_args__ = {"schema": SCHEMA}

    id = Column(Integer, primary_key=True, index=True)
    vacancy_id = Column(Integer, ForeignKey(f"{SCHEMA}.vacancies.id"), nullable=False)
    fullname = Column(String, nullable=False)
    resume_text = Column(Text, nullable=True)

    # Баллы: stage1_json (AI), stage2_json (HR вручную)
    stage1_json = Column(JSONB, default=dict)
    stage2_json = Column(JSONB, default=dict)
    profile_match_json = Column(JSONB, default=dict)
    total_score = Column(Float, default=0.0)

    # Текстовые ответы интервью
    text_results = Column(Text, default="", nullable=True)
    text_metrics = Column(Text, default="", nullable=True)
    text_supervisor = Column(Text, default="", nullable=True)
    text_success_case = Column(Text, default="", nullable=True)
    text_fail_case = Column(Text, default="", nullable=True)
    text_books = Column(Text, default="", nullable=True)
    text_salary = Column(Text, default="", nullable=True)
    text_questions = Column(Text, default="", nullable=True)
    text_hr_conclusion = Column(Text, default="", nullable=True)

    # Вопросы для собеседования, сгенерированные ИИ
    ai_interview_questions = Column(JSONB, default=lambda: [], nullable=True)

    # Детальная оценка (для Excel)
    career_promotions_count = Column(Integer, default=0)  # количество повышений
    metrics_complexity_score = Column(Integer, default=0)  # 0, 1 или 2 — "Точка А -> Точка Б"
    resume_strong_company = Column(Integer, default=0)  # 0 или 2 балла
    interview_knows_company_details = Column(Integer, default=0)  # 0 или 2 балла

    vacancy = relationship("Vacancy", back_populates="candidates")

    def __repr__(self):
        return f"<Candidate(fullname={self.fullname}, score={self.total_score})>"
