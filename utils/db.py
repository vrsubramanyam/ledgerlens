"""
Database layer — SQLite (dev) / PostgreSQL (prod).
Stores every analysis run for versioning and audit trail.
"""
import os, json
from datetime import datetime
from sqlalchemy import (create_engine, Column, Integer, String, Float,
                        DateTime, Text, Boolean, ForeignKey)
from sqlalchemy.orm import DeclarativeBase, sessionmaker, relationship
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./ledgerlens.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False}
                       if DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass


# ── ORM models ────────────────────────────────────────────────────────────────

class AnalysisRun(Base):
    """One complete analysis run per company / filing."""
    __tablename__ = "analysis_runs"

    id            = Column(Integer, primary_key=True, index=True)
    run_id        = Column(String(36), unique=True, index=True)   # UUID
    company_name  = Column(String(200))
    filing_year   = Column(Integer)
    filing_type   = Column(String(20))   # annual | quarterly
    source_file   = Column(String(500))  # original filename
    status        = Column(String(30))   # pending | reviewed | scored | complete | failed
    created_at    = Column(DateTime, default=datetime.utcnow)
    reviewed_at   = Column(DateTime, nullable=True)
    completed_at  = Column(DateTime, nullable=True)
    created_by    = Column(String(100), default="analyst")

    # FK to child tables
    extracted_data  = relationship("ExtractedData",  back_populates="run", uselist=False)
    scores          = relationship("FeatureScore",   back_populates="run")
    frs_result      = relationship("FRSResult",      back_populates="run", uselist=False)


class ExtractedData(Base):
    """Human-reviewed financial data extracted from the filing."""
    __tablename__ = "extracted_data"

    id              = Column(Integer, primary_key=True)
    run_id          = Column(String(36), ForeignKey("analysis_runs.run_id"))
    raw_json        = Column(Text)      # GPT-4o raw extraction
    reviewed_json   = Column(Text)      # analyst-approved version
    reviewer_notes  = Column(Text)
    reviewed        = Column(Boolean, default=False)
    reviewed_at     = Column(DateTime, nullable=True)

    run = relationship("AnalysisRun", back_populates="extracted_data")


class FeatureScore(Base):
    """Score from one feature (F4–F9) for a run."""
    __tablename__ = "feature_scores"

    id            = Column(Integer, primary_key=True)
    run_id        = Column(String(36), ForeignKey("analysis_runs.run_id"))
    feature_id    = Column(String(10))   # F4 … F9
    feature_name  = Column(String(100))
    raw_score     = Column(Float)        # model output
    normalised    = Column(Float)        # 0–100
    weight        = Column(Float)        # contribution to FRS
    shap_json     = Column(Text)         # top features as JSON list
    detail_json   = Column(Text)         # full model output

    run = relationship("AnalysisRun", back_populates="scores")


class FRSResult(Base):
    """Final aggregated Fraud Risk Score."""
    __tablename__ = "frs_results"

    id            = Column(Integer, primary_key=True)
    run_id        = Column(String(36), ForeignKey("analysis_runs.run_id"))
    frs           = Column(Float)        # 0–100
    band          = Column(String(20))   # Low / Medium / High / Critical
    summary       = Column(Text)         # narrative
    pdf_path      = Column(String(500))  # generated report path
    created_at    = Column(DateTime, default=datetime.utcnow)

    run = relationship("AnalysisRun", back_populates="frs_result")


def init_db():
    try:
        Base.metadata.create_all(bind=engine, checkfirst=True)
    except Exception as e:
        import sys
        print(f"[db] init_db skipped (non-fatal): {e}", file=sys.stderr)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
