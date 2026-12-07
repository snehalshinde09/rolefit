"""Private, in-memory resume text and field extraction."""

from __future__ import annotations

import io
import re

SKILL_TERMS = {
    "Python", "Java", "JavaScript", "TypeScript", "C++", "SQL", "R", "Go", "Flask", "Django", "FastAPI",
    "React", "Node.js", "HTML", "CSS", "Git", "Docker", "AWS", "Azure", "GCP", "Linux", "REST API",
    "Machine Learning", "Deep Learning", "NLP", "Natural Language Processing", "BERT", "spaCy", "scikit-learn",
    "TensorFlow", "PyTorch", "Pandas", "NumPy", "Data Analysis", "Statistics", "Excel", "Power BI", "Tableau",
    "PostgreSQL", "MySQL", "MongoDB", "Redis", "Kubernetes", "CI/CD", "Communication", "Leadership", "Project Management",
}


def _extract_text(data: bytes, extension: str) -> str:
    if extension == "txt":
        return data.decode("utf-8", errors="replace")
    if extension == "pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError("We couldn't read this PDF. Please check it opens correctly and is not password protected.") from exc
    if extension == "docx":
        try:
            from docx import Document
            document = Document(io.BytesIO(data))
            chunks = [p.text for p in document.paragraphs]
            for table in document.tables:
                chunks.extend(cell.text for row in table.rows for cell in row.cells)
            return "\n".join(chunks)
        except Exception as exc:
            raise ValueError("We couldn't read this DOCX. Please save it again as a standard Word document.") from exc
    raise ValueError("Unsupported resume file type.")


def _spacy_entities(text: str) -> dict[str, list[str]]:
    """Use spaCy NER if its English model exists; extraction remains useful without it."""
    entities: dict[str, list[str]] = {"organizations": [], "education": []}
    try:
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            return entities
        doc = nlp(text[:100_000])
        entities["organizations"] = list(dict.fromkeys(e.text.strip() for e in doc.ents if e.label_ == "ORG"))[:8]
        entities["education"] = list(dict.fromkeys(e.text.strip() for e in doc.ents if e.label_ in {"ORG", "FAC"} and re.search(r"university|college|institute|school", e.text, re.I)))[:5]
    except Exception:
        pass
    return entities


def parse_resume(data: bytes, extension: str) -> dict:
    text = _extract_text(data, extension)
    clean = re.sub(r"[ \t]+", " ", text)
    email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", clean)
    phone = re.search(r"(?:\+?\d[\d ()-]{7,}\d)", clean)
    skills = [term for term in sorted(SKILL_TERMS, key=str.casefold) if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", clean, re.I)]
    entities = _spacy_entities(clean)
    word_count = len(re.findall(r"\b\w+\b", clean))
    return {"text": clean, "email": email.group(0) if email else None, "phone": phone.group(0).strip() if phone else None,
            "skills": skills, "organizations": entities["organizations"], "word_count": word_count}
