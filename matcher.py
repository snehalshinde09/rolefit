"""TF-IDF and transformer-based semantic job ranking."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

JOBS = [
    {"title": "NLP / Machine Learning Engineer", "company": "Northstar AI", "location": "Remote · India", "level": "Entry level", "skills": ["Python", "NLP", "BERT", "scikit-learn", "spaCy"], "description": "Build natural language processing systems, evaluate transformer models, and ship Python services for document understanding and search."},
    {"title": "Data Analyst", "company": "Clearview Insights", "location": "Bengaluru, India", "level": "Entry level", "skills": ["Python", "SQL", "Pandas", "Statistics", "Power BI"], "description": "Turn business data into clear recommendations. Query relational databases, clean data with Python, analyze trends, and present dashboards to stakeholders."},
    {"title": "Python Backend Developer", "company": "Orbit Systems", "location": "Hybrid · Pune", "level": "Junior", "skills": ["Python", "Flask", "REST API", "PostgreSQL", "Docker"], "description": "Develop and maintain Flask APIs and backend services. Collaborate on database design, testing, code reviews, and reliable deployments."},
    {"title": "Frontend Developer", "company": "Brightside Digital", "location": "Remote · India", "level": "Junior", "skills": ["JavaScript", "TypeScript", "React", "HTML", "CSS"], "description": "Create accessible web interfaces with React and TypeScript. Work with designers and API teams to deliver responsive product experiences."},
    {"title": "Data Scientist", "company": "Aster Research", "location": "Hyderabad, India", "level": "Junior", "skills": ["Python", "Machine Learning", "scikit-learn", "Statistics", "SQL"], "description": "Explore datasets, train and validate machine learning models, communicate uncertainty, and work with product teams to improve data-driven decisions."},
    {"title": "Cloud & DevOps Associate", "company": "Cloudline Tech", "location": "Chennai, India", "level": "Entry level", "skills": ["AWS", "Linux", "Docker", "CI/CD", "Python"], "description": "Support cloud deployments and automation. Maintain Linux environments, build CI/CD workflows, and improve observability and service reliability."},
]


def _tfidf_scores(resume: str, jobs: list[dict]) -> list[float]:
    corpus = [resume] + [f"{j['title']} {j['description']} Skills: {' '.join(j['skills'])}" for j in jobs]
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit_transform(corpus)
    return cosine_similarity(matrix[0:1], matrix[1:]).ravel().tolist()


def _bert_scores(resume: str, jobs: list[dict]) -> list[float]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("BERT matching needs the optional AI dependencies. Install them with: pip install -r requirements-bert.txt") from exc
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    job_texts = [f"{j['title']}. {j['description']} Skills: {', '.join(j['skills'])}" for j in jobs]
    vectors = model.encode([resume, *job_texts], normalize_embeddings=True)
    return (vectors[1:] @ vectors[0]).tolist()


def match_jobs(resume: str, mode: str = "tfidf") -> tuple[list[dict], str]:
    if mode not in {"tfidf", "bert", "combined"}:
        mode = "tfidf"
    tfidf = _tfidf_scores(resume, JOBS)
    if mode == "tfidf":
        scores, note = tfidf, "TF-IDF scores reflect word and phrase overlap."
    else:
        bert = _bert_scores(resume, JOBS)
        if mode == "bert":
            scores, note = bert, "BERT sentence embeddings compare meaning, even when wording differs."
        else:
            scores = [0.4 * a + 0.6 * b for a, b in zip(tfidf, bert)]
            note = "Combined ranking weights semantic BERT similarity at 60% and TF-IDF overlap at 40%."
    results = []
    for job, score in zip(JOBS, scores):
        result = {**job, "score": max(0, min(100, round(float(score) * 100))), "matched_skills": [s for s in job["skills"] if s.casefold() in resume.casefold()]}
        results.append(result)
    return sorted(results, key=lambda item: item["score"], reverse=True), note
