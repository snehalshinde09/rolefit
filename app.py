"""Resume Parser & Job Matching System - Flask application."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

from matcher import JOBS, match_jobs
from parser import parse_resume

BASE_DIR = Path(__file__).resolve().parent
ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = Flask(__name__)
app.config.update(SECRET_KEY=os.environ.get("FLASK_SECRET_KEY", "local-development-key-change-me"), MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.get("/")
def index():
    return render_template("index.html", jobs=JOBS)


@app.post("/match")
def match():
    upload = request.files.get("resume")
    mode = request.form.get("mode", "tfidf")
    if not upload or not upload.filename:
        flash("Choose a resume file to get started.", "error")
        return redirect(url_for("index"))
    filename = secure_filename(upload.filename)
    if not allowed_file(filename):
        flash("Please upload a PDF, DOCX, or TXT resume.", "error")
        return redirect(url_for("index"))

    raw = upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        flash("The resume is larger than the 10 MB limit.", "error")
        return redirect(url_for("index"))
    try:
        resume = parse_resume(raw, filename.rsplit(".", 1)[1].lower())
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))

    if len(resume["text"].strip()) < 40:
        flash("We couldn't find enough readable text. If this is a scanned PDF, convert it to searchable text and try again.", "error")
        return redirect(url_for("index"))
    try:
        results, engine_note = match_jobs(resume["text"], mode)
    except RuntimeError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))
    return render_template("results.html", resume=resume, results=results, mode=mode, engine_note=engine_note)


@app.errorhandler(413)
def too_large(_error):
    flash("The resume is larger than the 10 MB limit.", "error")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1", port=int(os.environ.get("PORT", "5000")))
