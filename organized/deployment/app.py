"""PADS model gallery — Flask web app.

    python deployment/app.py            then open http://127.0.0.1:5000
"""
import os
import traceback

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

import services as S

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = S.MAX_ZIP_BYTES + 1024 * 1024

PAGES = [
    {"slug": "supervised", "title": "Supervised classifiers", "paradigm": "Supervised", "origin": "earlier work",
     "short": "LogReg · SVM · RF", "icon": "◆",
     "tagline": "Logistic regression, SVM and random forest on 5 inputs, evaluated on the shared 5 folds with a tuned decision threshold."},
    {"slug": "clustering", "title": "Clinical clustering", "paradigm": "Unsupervised", "origin": "friend's work",
     "short": "K-Medoids · Gower", "icon": "◎",
     "tagline": "K-Medoids (k = 3) on a weighted Gower distance between the questionnaire answers of all 469 participants."},
    {"slug": "label-propagation", "title": "Label propagation", "paradigm": "Semi-supervised", "origin": "friend's work",
     "short": "kNN graph", "icon": "⋯",
     "tagline": "Known diagnoses spread along a k-nearest-neighbour graph to the patients whose label is hidden."},
    {"slug": "association", "title": "Association rules", "paradigm": "Unsupervised · association", "origin": "new",
     "short": "Apriori + rule classifier", "icon": "⇢",
     "tagline": "Apriori finds which symptoms and smartwatch patterns occur together; class rules then explain each diagnosis."},
    {"slug": "semi", "title": "Self-training & co-training", "paradigm": "Semi-supervised", "origin": "new",
     "short": "pseudo-labels · 2 views", "icon": "⇄",
     "tagline": "With only a few labels, the models label the unlabeled patients they are sure about — co-training uses the questionnaire and the watch as two views."},
    {"slug": "weak", "title": "Labeling functions", "paradigm": "Weakly supervised", "origin": "new",
     "short": "data programming", "icon": "✎",
     "tagline": "No diagnosis used for training: 12 rules of thumb vote, a label model weighs them, an end model learns from their noisy labels."},
    {"slug": "mil", "title": "Multiple-instance learning", "paradigm": "Weakly supervised", "origin": "new",
     "short": "28 recordings per patient", "icon": "▦",
     "tagline": "Only the patient has a label, not each of the 28 recordings: MIL learns which tasks and wrists reveal Parkinson's."},
    {"slug": "ssl", "title": "Masked autoencoder", "paradigm": "Self-supervised", "origin": "new",
     "short": "pretext: rebuild hidden features", "icon": "◐",
     "tagline": "Pre-trained without labels to rebuild hidden features (DD patients included), then a linear probe with very few labels."},
]
BY_SLUG = {p["slug"]: p for p in PAGES}


@app.context_processor
def inject_pages():
    return {"PAGES": PAGES}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/model/<slug>")
def model_page(slug):
    if slug not in BY_SLUG:
        abort(404)
    i = PAGES.index(BY_SLUG[slug])
    return render_template(f"pages/{slug}.html", page=BY_SLUG[slug],
                           prev=PAGES[i - 1] if i > 0 else None, next=PAGES[i + 1] if i + 1 < len(PAGES) else None)


@app.route("/samples/<path:name>")
def samples(name):
    return send_from_directory(os.path.join(app.root_path, "samples"), name, as_attachment=True)


# ------------------------------------------------------------------ API
def fail(msg, code=400):
    return jsonify({"error": msg}), code


@app.route("/api/patient/<pid>")
def api_patient(pid):
    meta = S.data.load_meta()
    if pid not in meta.index:
        return fail("unknown patient", 404)
    return jsonify({"id": pid, "condition": meta.loc[pid, "condition"], "group": meta.loc[pid, "group"],
                    "fold": int(meta.loc[pid, "fold"]), "clinical": S.clinical_json_of(pid)})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    f = request.files.get("file")
    if f is None:
        return fail("no file sent")
    try:
        token, info = S.process_upload(f.read())
    except ValueError as e:
        return fail(str(e))
    return jsonify({"token": token, "info": info})


@app.route("/api/predict/<slug>", methods=["POST"])
def api_predict(slug):
    if slug not in S.PREDICTORS:
        return fail("unknown model", 404)
    payload = request.get_json(force=True, silent=True) or {}
    p = S.build_patient(payload)
    res = S.PREDICTORS[slug](p)
    res["watch"] = {"available": p.has_watch, "source": p.source, "info": {k: v for k, v in p.info.items() if k != "preview"}}
    return jsonify(res)


@app.route("/api/label-propagation/run", methods=["POST"])
def api_lp_run():
    q = request.get_json(force=True, silent=True) or {}
    inp = q.get("input", "clinical+pca")
    if inp not in ("clinical", "spectrum_pca", "clinical+pca", "clinical+movement"):
        return fail("unknown input")
    ratio = min(max(float(q.get("ratio", 0.2)), 0.03), 0.9)
    k = int(min(max(int(q.get("k", 3)), 1), 30))
    seed = int(q.get("seed", 0)) % 1000
    return jsonify(S.run_label_propagation(inp, ratio, k, seed))


@app.route("/api/weak/run", methods=["POST"])
def api_weak_run():
    q = request.get_json(force=True, silent=True) or {}
    v = q.get("version", "A")
    if v not in ("A", "B"):
        return fail("unknown version")
    try:
        return jsonify(S.run_weak(v, set(q.get("lfs", []))))
    except ValueError as e:
        return fail(str(e))


@app.route("/api/ssl/reconstruct", methods=["POST"])
def api_ssl():
    q = request.get_json(force=True, silent=True) or {}
    v = q.get("version", "B")
    mode = q.get("mode", "random")
    if v not in ("A", "B") or mode not in ("random", "questionnaire", "smartwatch"):
        return fail("bad parameters")
    p = S.build_patient(q)
    if not p.has_watch:
        return fail("choose smartwatch data (dataset patient or upload) first")
    X = p.table(S.data.VERSIONS[v]).values.astype(float)
    ratio = min(max(float(q.get("ratio", 0.3)), 0.05), 0.95)
    return jsonify(S.ssl_reconstruct(v, X, mode, ratio, int(q.get("seed", 0)) % 10000))


@app.errorhandler(Exception)
def on_error(e):
    if hasattr(e, "code") and isinstance(getattr(e, "code"), int) and e.code < 500:
        if request.path.startswith("/api/"):
            return fail(getattr(e, "description", str(e)), e.code)
        return e
    traceback.print_exc()
    return fail("server error: " + str(e), 500)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False, threaded=True)
