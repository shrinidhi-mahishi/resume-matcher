"""Semantic resume ↔ job-description matcher with skill gaps and ATS-style score."""

from __future__ import annotations

import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_LEXICON = {
    "python", "java", "javascript", "typescript", "go", "rust", "sql", "nosql",
    "pytorch", "tensorflow", "sklearn", "scikit-learn", "pandas", "numpy",
    "fastapi", "django", "flask", "react", "nextjs", "docker", "kubernetes",
    "aws", "gcp", "azure", "spark", "airflow", "mlflow", "langgraph", "langchain",
    "rag", "llm", "nlp", "transformers", "huggingface", "pgvector", "redis",
    "postgres", "mongodb", "ci/cd", "git", "linux", "fastapi", "rest", "graphql",
    "bert", "embeddings", "vector", "kafka", "terraform", "prometheus",
}

SECTION_WEIGHTS = {
    "skills": 0.35,
    "semantic": 0.40,
    "experience_signals": 0.15,
    "education_signals": 0.10,
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_skills(text: str) -> list[str]:
    t = _norm(text)
    # also split on punctuation variants
    found = set()
    for skill in SKILL_LEXICON:
        if skill in t or skill.replace("-", " ") in t:
            found.add(skill)
    # CamelCase / acronym tokens
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9+.#/-]{1,24}", text):
        low = tok.lower()
        if low in SKILL_LEXICON:
            found.add(low)
    return sorted(found)


def experience_years(text: str) -> float | None:
    m = re.search(r"(\d+)\+?\s*(?:years?|yrs?)", text, re.I)
    return float(m.group(1)) if m else None


def has_education(text: str) -> bool:
    return bool(re.search(r"\b(b\.?s\.?|m\.?s\.?|ph\.?d\.?|bachelor|master|degree)\b", text, re.I))


@dataclass
class MatchResult:
    ats_score: float
    semantic_similarity: float
    skill_coverage: float
    matched_skills: list[str]
    missing_skills: list[str]
    resume_skills: list[str]
    jd_skills: list[str]
    breakdown: dict
    recommendation: str


def match_resume_to_jd(resume: str, jd: str) -> dict:
    resume_skills = extract_skills(resume)
    jd_skills = extract_skills(jd)
    matched = sorted(set(resume_skills) & set(jd_skills))
    missing = sorted(set(jd_skills) - set(resume_skills))
    coverage = len(matched) / max(len(jd_skills), 1)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english")
    try:
        X = vec.fit_transform([resume, jd])
        semantic = float(cosine_similarity(X[0:1], X[1:2])[0, 0])
    except ValueError:
        semantic = 0.0

    yrs_r = experience_years(resume) or 0.0
    yrs_j = experience_years(jd)
    if yrs_j is None:
        exp_score = 0.7 if yrs_r > 0 else 0.4
    else:
        exp_score = min(1.0, yrs_r / max(yrs_j, 1.0))

    edu_score = 1.0 if has_education(resume) else 0.4
    # JD may not require degree
    if not has_education(jd):
        edu_score = max(edu_score, 0.8)

    breakdown = {
        "skills": round(coverage, 3),
        "semantic": round(semantic, 3),
        "experience_signals": round(exp_score, 3),
        "education_signals": round(edu_score, 3),
    }
    ats = sum(breakdown[k] * SECTION_WEIGHTS[k] for k in SECTION_WEIGHTS)
    ats_pct = round(100 * ats, 1)

    if ats_pct >= 75:
        rec = "STRONG_MATCH"
    elif ats_pct >= 55:
        rec = "GOOD_MATCH"
    elif ats_pct >= 35:
        rec = "PARTIAL_MATCH"
    else:
        rec = "WEAK_MATCH"

    return {
        "ats_score": ats_pct,
        "recommendation": rec,
        "semantic_similarity": breakdown["semantic"],
        "skill_coverage": breakdown["skills"],
        "matched_skills": matched,
        "missing_skills": missing,
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "breakdown": breakdown,
        "weights": SECTION_WEIGHTS,
        "explain": (
            f"ATS-style score blends skill coverage ({coverage:.0%}), "
            f"TF-IDF semantic similarity ({semantic:.2f}), experience, and education signals."
        ),
    }


SAMPLE_RESUME = """
Jane Doe — Senior ML Engineer
Email: jane@example.com | 6 years experience | M.S. Computer Science

Skills: Python, PyTorch, NLP, Transformers, FastAPI, Docker, AWS, PostgreSQL, RAG, LangChain, MLflow

Experience:
- Built production RAG pipelines with pgvector and evaluation gates.
- Fine-tuned LLMs with LoRA; deployed FastAPI microservices on Kubernetes.
- Partnered with platform teams on CI/CD and model monitoring.
"""

SAMPLE_JD = """
We seek an ML Engineer with 5+ years experience.
Must have: Python, PyTorch or TensorFlow, NLP/Transformers, FastAPI, Docker, AWS.
Nice to have: RAG, LangGraph, Kubernetes, MLflow, SQL.
Bachelor's or Master's degree preferred.
"""
