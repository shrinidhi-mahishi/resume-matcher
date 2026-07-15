# Resume Matcher

Semantic **resume ↔ job-description** matching with skill gaps and an explainable ATS-style score.

## What it demonstrates

- Skill lexicon extraction (tech stack NER-lite)
- TF-IDF cosine semantic similarity
- Weighted ATS score: skills · semantic · experience · education
- Missing-skill gap report + match recommendation band

Upgrade path: swap TF-IDF for `sentence-transformers` embeddings.

## Quick start

```bash
cd resume-matcher
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8030
```

## Author

Shrinidhi Mahishi — Principal Data Scientist · NLP / GenAI
