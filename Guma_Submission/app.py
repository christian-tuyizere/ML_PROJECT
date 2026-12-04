"""Local Flask demo for Guma's supervised HS chapter classifier."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, Response, render_template_string, request
from markupsafe import escape
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
bundle = joblib.load(ROOT / "models" / "guma_model.joblib")
classifier_vectorizer = bundle["classifier_vectorizer"]
chapter_classifier = bundle["chapter_classifier"]
search_vectorizer = bundle["search_vectorizer"]
search_matrix = bundle["search_matrix"]
catalog = pd.DataFrame(bundle["catalog"])
chapters_to_search = int(bundle["chapters_to_search"])
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Guma | HS code assistant</title>
<style>:root{--ink:#142923;--muted:#52645d;--green:#145b43;--lime:#c9ec8d;--paper:#f4f7f2;--line:#d6dfd9}*{box-sizing:border-box}body{margin:0;background:var(--paper);font:16px/1.5 Arial,sans-serif;color:var(--ink)}header{background:#102a21;color:white;padding:28px max(calc((100% - 1000px)/2),24px)}header small{color:var(--lime);letter-spacing:.13em;font-weight:bold}header h1{font-size:34px;margin:5px 0}header p{color:#d2e0d7;margin:0;max-width:760px}main{max-width:1000px;margin:28px auto;padding:0 24px}.notice{border-left:4px solid #d29b26;background:#fff7e5;padding:12px 16px;color:#544219;margin-bottom:20px}form{background:white;border:1px solid var(--line);padding:22px;border-radius:12px}label{font-weight:bold;display:block;margin-bottom:8px}textarea{width:100%;min-height:100px;border:1px solid #abbab1;border-radius:8px;padding:12px;font:inherit;resize:vertical}button{border:0;border-radius:7px;background:var(--green);color:white;padding:11px 18px;font-weight:bold;font-size:15px;margin-top:12px;cursor:pointer}.results{margin-top:26px}.results h2{font-size:22px}.row{background:white;border:1px solid var(--line);border-radius:10px;padding:16px;margin:12px 0;display:grid;grid-template-columns:120px 1fr;gap:14px}.code{font-size:19px;font-weight:bold;color:var(--green)}.score,.source{font-size:13px;color:var(--muted)}.desc{margin-top:4px}.fine{font-size:13px;color:var(--muted);margin-top:20px}footer{border-top:1px solid var(--line);margin-top:28px;padding:18px 0;color:var(--muted);font-size:13px}@media(max-width:600px){header h1{font-size:27px}.row{grid-template-columns:1fr;gap:2px}}</style></head><body>
<header><small>GUMA · CUSTOMS CLASSIFICATION</small><h1>Classify a product description</h1><p>A supervised model predicts the likely 2-digit HS chapter. Guma then ranks matching 8-digit EAC tariff lines within its top chapters, using the 2022 base updated through June 2025.</p></header><main>
<div class="notice"><b>Decision support only.</b> Chapter scores are not calibrated probabilities and the line match score is not confidence. Confirm product facts, tariff notes, and the applicable legal rules before filing.</div>
<form method="post"><label for="description">Product description</label><textarea id="description" name="description" placeholder="Include material, function, and intended use" required>{{ query }}</textarea><div class="source">Specific product facts generally help more than a short trade name.</div><button type="submit">Classify and rank tariff lines</button></form>
<section class="results"><h2>Batch search</h2><form method="post" action="/batch" enctype="multipart/form-data"><label for="file">CSV with a description column, up to 200 rows</label><input id="file" name="file" type="file" accept=".csv,text/csv" required><br><button type="submit">Download ranked results</button></form></section>
{% if results is not none %}<section class="results"><h2>Predicted chapter</h2><p>Chapter {{ chapter }} · model score {{ '%.3f'|format(chapter_score) }}. Top chapter predictions: {{ alternatives }}.</p><h2>Top tariff candidates</h2>{% for item in results %}<article class="row"><div><div class="code">{{ item.code }}</div><div class="score">Text match {{ '%.3f'|format(item.score) }}</div></div><div><div class="desc">{{ item.description }}</div><div class="source">Chapter {{ item.chapter }} · rank {{ loop.index }}</div></div></article>{% endfor %}</section>{% endif %}
<p class="fine">Catalog source: EAC CET 2022 base with supplied structural and description updates through June 2025. This prototype does not calculate duty or store shipment identifiers.</p><footer>Guma · TUYIZERE Christian · Practical ML project</footer></main></body></html>"""


def classify(description: str, k: int = 5) -> tuple[list[dict], str, float, str]:
    probabilities = chapter_classifier.predict_proba(classifier_vectorizer.transform([description]))[0]
    classes = np.asarray(chapter_classifier.classes_, dtype=str)
    order = np.argsort(probabilities)[::-1]
    allowed = set(classes[order[:chapters_to_search]])
    query = search_vectorizer.transform([description])
    scores = cosine_similarity(query, search_matrix).ravel()
    indices = np.flatnonzero(catalog["chapter"].astype(str).isin(allowed).to_numpy())
    indices = sorted(indices, key=lambda i: scores[i], reverse=True)[:k]
    results = [{"code": str(catalog.iloc[i]["code"]), "description": str(catalog.iloc[i]["description"]), "chapter": str(catalog.iloc[i]["chapter"]), "score": float(scores[i])} for i in indices]
    top = int(order[0])
    alternatives = ", ".join(f"{classes[i]} ({probabilities[i]:.2f})" for i in order[:3])
    return results, classes[top], float(probabilities[top]), alternatives


@app.route("/", methods=["GET", "POST"])
def home():
    query = request.form.get("description", "") if request.method == "POST" else ""
    if len(query) > 2000:
        return "Description is too long. Enter up to 2,000 characters.", 400
    results, chapter, score, alternatives = classify(query) if query.strip() else (None, "", 0, "")
    return render_template_string(PAGE, query=escape(query), results=results, chapter=chapter, chapter_score=score, alternatives=alternatives)


@app.route("/batch", methods=["POST"])
def batch():
    upload = request.files.get("file")
    if not upload:
        return {"error": "Upload a CSV with a description column."}, 400
    try:
        source = pd.read_csv(upload)
    except Exception:
        return {"error": "The upload could not be read as CSV."}, 400
    if "description" not in source.columns or source.empty:
        return {"error": "CSV must contain at least one row and a description column."}, 400
    if len(source) > 200:
        return {"error": "Upload up to 200 rows at a time."}, 400
    rows = []
    for row_number, description in enumerate(source["description"].fillna("").astype(str), start=1):
        if not description.strip():
            continue
        results, chapter, chapter_score, _ = classify(description)
        for rank, result in enumerate(results, start=1):
            rows.append({"row": row_number, "input_description": description, "predicted_chapter": chapter, "chapter_score": f"{chapter_score:.4f}", "rank": rank, "code": result["code"], "tariff_description": result["description"], "candidate_chapter": result["chapter"], "text_match_score": f"{result['score']:.4f}"})
    output = io.StringIO(newline="")
    fields = ["row", "input_description", "predicted_chapter", "chapter_score", "rank", "code", "tariff_description", "candidate_chapter", "text_match_score"]
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader(); writer.writerows(rows)
    return Response(output.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=guma_batch_results.csv"})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8501, debug=False)
