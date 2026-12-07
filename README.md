# RoleFit — Resume Parser & Job Matching System

A fresh Flask project based on the resume description. Upload a PDF, DOCX, or TXT resume to extract contact details and skills, then rank sample jobs with TF-IDF, BERT sentence embeddings, or a combined score. spaCy named-entity recognition is used when its English model is installed. Uploaded files are analyzed in memory and are not written to disk.

## Run locally

```powershell
cd resume-job-matcher
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python app.py
```

Open http://127.0.0.1:5000. spaCy model download is optional; without it, the app still extracts skills and ranks jobs.

## Enable BERT matching

Install the optional transformer stack (first install can be large):

```powershell
python -m pip install -r requirements-bert.txt
```

The first BERT analysis downloads `sentence-transformers/all-MiniLM-L6-v2` from Hugging Face. Choose **Semantic** for BERT similarity or **Balanced** for 60% BERT + 40% TF-IDF. Keyword matching works without the model download.

## What it includes

- PDF, DOCX and TXT resume parsing, with a 10 MB upload limit.
- Email and phone detection, skill extraction, and optional spaCy organization entities.
- Ranked role cards with similarity scores and matched skills.
- Six built-in sample roles. Edit `JOBS` in `matcher.py` to change the catalog.
- No database and no saved resume files.

## Privacy and deployment

This starter is designed for local use. It does not persist uploads. Before deploying publicly, set a strong `FLASK_SECRET_KEY`, run behind a production WSGI server, add CSRF protection and rate limiting, review uploaded file handling, and publish an appropriate privacy notice.
