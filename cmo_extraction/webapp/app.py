"""Local search UI over the CMO store -- a thin Flask wrapper around
scripts/search.py so the weighted multi-field ranking and match-strength
breakdown can actually be seen and clicked through, while the extraction
corpus is still being built out."""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from search import DB_PATH, _load_cache, search  # noqa: E402

from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

app = Flask(__name__)

# Load the embeddings cache once at process startup (module import time),
# not on the first visitor's request -- avoids the first search after a
# cold start timing out while it builds the cache.
_load_cache()

# Rate limiting: a search costs a (tiny) real OpenAI API call, so this is a
# secondary safety net against someone hammering the endpoint and running up
# the bill, on top of the hard budget cap already set in the OpenAI
# dashboard (the actual backstop). Deliberately NOT a `default_limits` that
# would also cover "/" and "/api/stats": those cost nothing (a static page,
# a cheap local DB count), so there's nothing to protect there, and several
# colleagues testing from behind the same shared/university IP were able to
# exhaust a blanket "200 per day" after little more than a hundred ordinary
# page loads -- before a single search. The limit below applies to
# /api/search only.
limiter = Limiter(get_remote_address, app=app)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats")
def api_stats():
    conn = sqlite3.connect(DB_PATH)
    n_articles = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    n_cmos = conn.execute("SELECT COUNT(*) FROM cmos").fetchone()[0]
    conn.close()
    return jsonify({"n_articles": n_articles, "n_cmos": n_cmos})


@app.route("/api/search")
@limiter.limit("15 per minute; 1000 per day")
def api_search():
    context_q = request.args.get("qc", "").strip()
    mechanism_q = request.args.get("qm", "").strip()
    outcome_q = request.args.get("qo", "").strip()
    # Mechanism is optional (search on a known Context + desired Outcome to
    # find which mechanism gets you there) -- Context and Outcome are not.
    if not (context_q and outcome_q):
        return jsonify({"error": "The more detail you can give about what you're looking for, the better the search can help -- at least Context and Outcome are needed."}), 400
    w_c = float(request.args.get("wc", 1))
    w_m = float(request.args.get("wm", 1))
    w_o = float(request.args.get("wo", 1))
    top_k = max(1, min(50, int(request.args.get("top_k", 10))))
    tiers_param = request.args.get("tiers", "").strip()
    tiers = set(tiers_param.split(",")) if tiers_param else None
    results = search(context_q, mechanism_q, outcome_q, w_c, w_m, w_o, top_k=top_k, tiers=tiers)
    return jsonify({"results": results})


if __name__ == "__main__":
    # Local dev only -- in production, a WSGI server (gunicorn) imports `app`
    # directly and this block never runs. PORT/DEBUG let the same file adapt
    # without code changes if a host ever invokes it this way too.
    port = int(os.environ.get("PORT", 5050))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
