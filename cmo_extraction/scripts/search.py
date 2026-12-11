"""Weighted CMO search, per the agreed design:
  score = 0.3 * sim(C+M+O, CMO) + 0.7 * (w_c*sim(C,C) + w_m*sim(M,M) + w_o*sim(O,O))
with w_c + w_m + w_o normalised to 1 regardless of what's passed in. The user
supplies Context, Mechanism and Outcome as three separate query fields: the
0.3 term compares their combination against the stored CMO's full text (the
"is this already out there" / "is this similar to mine" check), the 0.7 term
compares each field against its own stored field specifically. Four
embeddings (combined + C + M + O) are fetched in a single OpenAI call.

Performance note: all CMOs/embeddings are loaded ONCE per process (module-
level cache) into a handful of big numpy matrices, pre-normalised so a
similarity search at query time is a single vectorised dot product across
every row at once -- not a Python loop per CMO. The earlier per-request,
per-CMO Python loop was fast enough locally but timed out / got OOM-killed
on a resource-constrained host once the corpus grew past ~15k CMOs."""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
from openai import OpenAI

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "cmo_store.sqlite"
SETTINGS_PATH = Path(__file__).resolve().parent.parent.parent / ".claude" / "settings.local.json"
MODEL = "text-embedding-3-small"
CMO_WEIGHT = 0.3
FIELDS = ("cmo", "context", "mechanism", "outcome")

_cache: dict | None = None


def load_api_key() -> str:
    """Prefer CMO_SEARCH_OPENAI_KEY (set by the hosting platform in
    production); fall back to the local-dev settings file so nothing changes
    for local use. Deliberately NOT named plain OPENAI_API_KEY: a stale
    OS-level env var under that name has repeatedly shadowed the real key on
    this machine (see project history) -- a distinct name sidesteps it."""
    env_key = os.environ.get("CMO_SEARCH_OPENAI_KEY")
    if env_key:
        return env_key
    data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    return data["env"]["OPENAI_API_KEY"]


def _normalise_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # guard against a theoretical all-zero embedding
    return mat / norms


def _load_cache() -> dict:
    global _cache
    if _cache is not None:
        return _cache

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT c.cmo_id, c.article_key, c.tier, c.label, c.display_title, c.context, c.mechanism, c.outcome, "
        "a.title, a.doi, a.source_url, a.short_description, c.mechanism_keywords "
        "FROM cmos c JOIN articles a ON a.article_key = c.article_key"
    ).fetchall()

    n = len(rows)
    cmo_id_to_idx = {r[0]: i for i, r in enumerate(rows)}
    # float16, not float32: halves resident memory for the embedding set
    # (~360MB -> ~180MB at this corpus size) with no meaningful loss of
    # ranking precision -- this is what made the app OOM on a 512MB host.
    # Allocating directly as float16 (rather than building float32 then
    # casting down) avoids ever holding both full copies in memory at once;
    # each row is downcast individually on assignment.
    mats = {f: np.zeros((n, 1536), dtype="float16") for f in FIELDS}

    for cmo_id, field, _model, _dim, vector in cur.execute(
        "SELECT cmo_id, field, model, dim, vector FROM cmo_embeddings"
    ):
        idx = cmo_id_to_idx.get(cmo_id)
        if idx is None:
            continue  # embedding for a cmo_id not in `rows` (shouldn't happen)
        mats[field][idx] = np.frombuffer(vector, dtype="float32")
    conn.close()

    for f in FIELDS:
        mats[f] = _normalise_rows(mats[f])

    _cache = {
        "meta": rows,  # (cmo_id, article_key, tier, label, display_title, context, mechanism, outcome, title, doi, source_url, short_description, mechanism_keywords)
        "mats": mats,
    }
    return _cache


def search(
    context_q: str, mechanism_q: str, outcome_q: str, w_c: float, w_m: float, w_o: float,
    top_k: int = 5, tiers: set[str] | None = None,
) -> list[dict]:
    # Mechanism is optional -- lets someone search on a known Context and
    # desired Outcome to find which mechanisms the literature reports getting
    # from one to the other. An empty mechanism_q can't be embedded
    # meaningfully, so it's dropped from both the combined-CMO query and the
    # weighted sum (its weight share goes entirely to Context/Outcome).
    if not mechanism_q:
        w_m = 0.0
    total = w_c + w_m + w_o
    w_c, w_m, w_o = w_c / total, w_m / total, w_o / total

    # Same "Context: ... | Mechanism: ... | Outcome: ..." shape used when the
    # stored cmo_text was embedded (see insert_batch.py's cmo_text()), so the
    # combined query lands in the same part of embedding space as a CMO
    # that genuinely matches on all three parts together. When mechanism_q is
    # empty, that segment is left out rather than embedding an empty clause.
    parts = [f"Context: {context_q}"]
    if mechanism_q:
        parts.append(f"Mechanism: {mechanism_q}")
    parts.append(f"Outcome: {outcome_q}")
    combined_q = " | ".join(parts)

    client = OpenAI(api_key=load_api_key())
    names = ["cmo", "context", "outcome"]
    inputs = [combined_q, context_q, outcome_q]
    if mechanism_q:
        names.append("mechanism")
        inputs.append(mechanism_q)
    # One call, N inputs: cheaper and faster than separate round trips.
    embeddings = client.embeddings.create(model=MODEL, input=inputs).data
    q_vecs = {}
    for name, item in zip(names, embeddings):
        v = np.array(item.embedding, dtype="float32")
        v = v / (np.linalg.norm(v) or 1.0)
        # Cast down to float16 to match the cached matrices -- mixing float32
        # into a float16 @ dot-product would make numpy upcast the WHOLE
        # cached matrix to float32 for the operation, doubling memory again.
        q_vecs[name] = v.astype("float16")

    cache = _load_cache()
    mats = cache["mats"]
    n = mats["cmo"].shape[0]

    sim_cmo = (mats["cmo"] @ q_vecs["cmo"]).astype("float32")
    sim_c = (mats["context"] @ q_vecs["context"]).astype("float32")
    sim_o = (mats["outcome"] @ q_vecs["outcome"]).astype("float32")
    # w_m is 0 here (and term_m below drops out) when mechanism_q was empty,
    # so this all-zero stand-in is never actually used in the score.
    sim_m = (mats["mechanism"] @ q_vecs["mechanism"]).astype("float32") if mechanism_q else np.zeros(n, dtype="float32")

    term_cmo = CMO_WEIGHT * sim_cmo
    term_c = (1 - CMO_WEIGHT) * w_c * sim_c
    term_m = (1 - CMO_WEIGHT) * w_m * sim_m
    term_o = (1 - CMO_WEIGHT) * w_o * sim_o
    score = term_cmo + term_c + term_m + term_o

    # share of the final score contributed by each part, i.e. "why this
    # landed here" -- not the raw match quality (see conversation: raw
    # cosine similarity sits in a narrow band and reads as misleadingly
    # mediocre even for the best hit). Guards against score<=0 (all-
    # negative similarities), an edge case rather than the normal path.
    abs_sum = np.abs(term_cmo) + np.abs(term_c) + np.abs(term_m) + np.abs(term_o)
    pct_basis = np.where(score > 0, score, np.where(abs_sum > 0, abs_sum, 1.0))
    pct_cmo = 100 * term_cmo / pct_basis
    pct_c = 100 * term_c / pct_basis
    pct_m = 100 * term_m / pct_basis
    pct_o = 100 * term_o / pct_basis

    if tiers:
        # Excluded tiers are pushed to -inf so they can never land in the
        # top_k, rather than filtering the arrays (which would desync every
        # other per-row array computed above).
        tier_mask = np.array([meta_row[2] in tiers for meta_row in cache["meta"]])
        score = np.where(tier_mask, score, -np.inf)

    top_k = min(top_k, int(np.isfinite(score).sum()))
    if top_k == 0:
        return []
    top_idx = np.argpartition(-score, top_k - 1)[:top_k]
    top_idx = top_idx[np.argsort(-score[top_idx])]

    meta = cache["meta"]
    results = []
    for i in top_idx:
        cmo_id, article_key, tier, label, display_title, context, mechanism, outcome, title, doi, source_url, short_description, mechanism_keywords_json = meta[i]
        try:
            mechanism_keywords = json.loads(mechanism_keywords_json) if mechanism_keywords_json else []
        except (TypeError, ValueError):
            mechanism_keywords = []
        results.append({
            "score": float(score[i]), "sim_cmo": float(sim_cmo[i]), "sim_c": float(sim_c[i]),
            "sim_m": float(sim_m[i]), "sim_o": float(sim_o[i]),
            "pct_cmo": float(pct_cmo[i]), "pct_c": float(pct_c[i]), "pct_m": float(pct_m[i]), "pct_o": float(pct_o[i]),
            "cmo_id": cmo_id, "article_key": article_key, "tier": tier, "label": label,
            # display_title/short_description are LLM-generated (see
            # generate_display_titles.py / generate_article_descriptions.py);
            # fall back to the raw label/full title if generation hasn't
            # reached this row yet, so the UI never shows a blank heading.
            "display_title": display_title or label,
            "context": context, "mechanism": mechanism, "outcome": outcome,
            "title": title, "doi": doi, "source_url": source_url,
            "article_description": short_description,
            # Pre-computed (see generate_mechanism_keywords.py), used by the UI
            # to highlight what characterises the mechanism when it searched
            # on Context+Outcome alone (mechanism_q empty) and so has no query
            # words of its own to highlight there instead.
            "mechanism_keywords": mechanism_keywords,
        })
    return results


if __name__ == "__main__":
    import sys
    # python search.py "<context>" "<mechanism>" "<outcome>" [wc wm wo]
    context_q = sys.argv[1] if len(sys.argv) > 1 else "a lack of trust between professionals"
    mechanism_q = sys.argv[2] if len(sys.argv) > 2 else "undermines a working relationship"
    outcome_q = sys.argv[3] if len(sys.argv) > 3 else "poor collaboration"
    w_c, w_m, w_o = (float(x) for x in sys.argv[4:7]) if len(sys.argv) > 6 else (1 / 3, 1 / 3, 1 / 3)

    print(f"C={context_q!r}  M={mechanism_q!r}  O={outcome_q!r}  weights (C,M,O)=({w_c:.2f},{w_m:.2f},{w_o:.2f})\n")
    for i, r in enumerate(search(context_q, mechanism_q, outcome_q, w_c, w_m, w_o), 1):
        print(f"#{i} score={r['score']:.3f}  tier={r['tier']}")
        print(f"    bijdrage aan score -- CMO {r['pct_cmo']:.0f}% | C {r['pct_c']:.0f}% | M {r['pct_m']:.0f}% | O {r['pct_o']:.0f}%")
        print(f"    ruwe similarity    -- cmo={r['sim_cmo']:.3f} c={r['sim_c']:.3f} m={r['sim_m']:.3f} o={r['sim_o']:.3f}")
        print(f"    {r['display_title']}  (raw label: {r['label']})")
        print(f"    C: {r['context'][:100]}")
        print(f"    M: {r['mechanism'][:100]}")
        print(f"    O: {r['outcome'][:100]}")
        print(f"    -- {r['title'][:70]}  DOI: {r['doi']}  {r['source_url']}")
        print(f"       {r['article_description']}")
        print()
