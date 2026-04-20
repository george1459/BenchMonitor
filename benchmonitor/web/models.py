"""SQLAlchemy ORM models for BenchMonitor web storage."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Run(Base):
    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    benchmark: Mapped[str] = mapped_column(String(255), index=True)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=datetime.utcnow
    )
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    original_paper_id: Mapped[Optional[str]] = mapped_column(String(64))
    notes: Mapped[Optional[str]] = mapped_column(Text)
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    table_markdown: Mapped[Optional[str]] = mapped_column(Text)
    skip_abstract: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    papers: Mapped[List["RunPaper"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    metrics: Mapped[List["Metric"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )
    progress_events: Mapped[List["RunProgress"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    year: Mapped[Optional[int]] = mapped_column()
    venue: Mapped[Optional[str]] = mapped_column(Text)
    url: Mapped[Optional[str]] = mapped_column(Text)
    abstract: Mapped[Optional[str]] = mapped_column(Text)

    runs: Mapped[List["RunPaper"]] = relationship(back_populates="paper")


class RunPaper(Base):
    __tablename__ = "run_papers"
    __table_args__ = (
        UniqueConstraint("run_id", "paper_id", name="uq_run_paper"),
    )

    run_id: Mapped[str] = mapped_column(
        UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True
    )
    paper_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )

    run: Mapped[Run] = relationship(back_populates="papers")
    paper: Mapped[Paper] = relationship(back_populates="runs")


class Metric(Base):
    __tablename__ = "metrics"

    run_id: Mapped[str] = mapped_column(
        UUID(as_uuid=True), ForeignKey("runs.id", ondelete="CASCADE"), primary_key=True
    )
    paper_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    approach: Mapped[str] = mapped_column(String(255), primary_key=True)
    metric_name: Mapped[str] = mapped_column(String(255), primary_key=True)
    metric_value: Mapped[str] = mapped_column(Text)
    raw_data: Mapped[dict] = mapped_column(JSON, default=dict)

    run: Mapped[Run] = relationship(back_populates="metrics")


class RunProgress(Base):
    __tablename__ = "run_progress"

    run_id: Mapped[str] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("runs.id", ondelete="CASCADE"),
        primary_key=True,
    )
    citation_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    paper_id: Mapped[Optional[str]] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default="analyzing")
    reason: Mapped[Optional[str]] = mapped_column(Text)
    title: Mapped[Optional[str]] = mapped_column(Text)
    venue: Mapped[Optional[str]] = mapped_column(Text)
    url: Mapped[Optional[str]] = mapped_column(Text)
    year: Mapped[Optional[int]] = mapped_column()
    authors: Mapped[list] = mapped_column(JSON, default=list)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=datetime.utcnow, onupdate=datetime.utcnow
    )
    run: Mapped[Run] = relationship(back_populates="progress_events")
