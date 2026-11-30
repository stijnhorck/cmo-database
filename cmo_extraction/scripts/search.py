"""Weighted CMO search, per the agreed design:
  score = 0.5 * sim(query, CMO) + 0.5 * (w_c*sim(query,C) + w_m*sim(query,M) + w_o*sim(query,O))
with w_c + w_m + w_o normalised to 1 regardless of what's passed in.
One query embedding is computed and compared against all 4 stored vectors
per CMO (same embedding space), so no repeated query-embedding calls."""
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
CMO_WEIGHT = 0.5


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


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def search(query: str, w_c: float, w_m: float, w_o: float, top_k: int = 5) -> list[dict]:
    total = w_c + w_m + w_o
    w_c, w_m, w_o = w_c / total, w_m / total, w_o / total

    client = OpenAI(api_key=load_api_key())
    q_vec = np.array(client.embeddings.create(model=MODEL, input=[query]).data[0].embedding, dtype="float32")

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    rows = cur.execute(
        "SELECT c.cmo_id, c.article_key, c.tier, c.label, c.context, c.mechanism, c.outcome, "
        "a.title, a.doi, a.source_url "
        "FROM cmos c JOIN articles a ON a.article_key = c.article_key"
    ).fetchall()
    emb = {r[0]: {} for r in rows}
    for cmo_id, field, _, _, vector in cur.execute("SELECT cmo_id, field, model, dim, vector FROM cmo_embeddings"):
        emb[cmo_id][field] = np.frombuffer(vector, dtype="float32")

    results = []
    for (cmo_id, article_key, tier, label, context, mechanism, outcome, title, doi, source_url) in rows:
        v = emb[cmo_id]
        sim_cmo = cosine(q_vec, v["cmo"])
        sim_c = cosine(q_vec, v["context"])
        sim_m = cosine(q_vec, v["mechanism"])
        sim_o = cosine(q_vec, v["outcome"])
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
        pct_basis = score if score > 0 else sum(abs(t) for t in (term_cmo, term_c, term_m, term_o)) or 1.0
        pct_cmo = 100 * term_cmo / pct_basis
        pct_c = 100 * term_c / pct_basis
        pct_m = 100 * term_m / pct_basis
        pct_o = 100 * term_o / pct_basis
        results.append({
            "score": score, "sim_cmo": sim_cmo, "sim_c": sim_c, "sim_m": sim_m, "sim_o": sim_o,
            "pct_cmo": pct_cmo, "pct_c": pct_c, "pct_m": pct_m, "pct_o": pct_o,
            "cmo_id": cmo_id, "article_key": article_key, "tier": tier, "label": label,
            "context": context, "mechanism": mechanism, "outcome": outcome,
            "title": title, "doi": doi, "source_url": source_url,
        })
    results.sort(key=lambda r: r["score"], reverse=True)
    conn.close()
    return results[:top_k]


if __name__ == "__main__":
    import sys
    query = sys.argv[1] if len(sys.argv) > 1 else "lack of trust undermines a working relationship"
    w_c, w_m, w_o = (float(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (1 / 3, 1 / 3, 1 / 3)

    print(f"Query: {query!r}  weights (C,M,O)=({w_c:.2f},{w_m:.2f},{w_o:.2f})\n")
    for i, r in enumerate(search(query, w_c, w_m, w_o), 1):
        print(f"#{i} score={r['score']:.3f}  tier={r['tier']}")
        print(f"    bijdrage aan score -- CMO {r['pct_cmo']:.0f}% | C {r['pct_c']:.0f}% | M {r['pct_m']:.0f}% | O {r['pct_o']:.0f}%")
        print(f"    ruwe similarity    -- cmo={r['sim_cmo']:.3f} c={r['sim_c']:.3f} m={r['sim_m']:.3f} o={r['sim_o']:.3f}")
        print(f"    {r['label']}")
        print(f"    C: {r['context'][:100]}")
        print(f"    M: {r['mechanism'][:100]}")
        print(f"    O: {r['outcome'][:100]}")
        print(f"    -- {r['title'][:70]}  DOI: {r['doi']}  {r['source_url']}")
        print()
