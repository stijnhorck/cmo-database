"""Shared extraction instructions for the Anthropic Batch API run -- the same
methodology used throughout this project (in-chat agents + the GPT setup),
without the full worked few-shot examples (those would be far too expensive
to repeat on every one of ~900 batch requests; the methodology-only prompt
below has already produced excellent, independently-validated results across
dozens of articles)."""

INSTRUCTIONS = """You are extracting CMO (Context-Mechanism-Outcome) configurations from a realist-review academic article, for a research database project. This is a well-established methodology from realist synthesis/evaluation research (Pawson & Tilley). A CMO configuration is a causal claim of the form: "When [context] (C), [mechanism] (M) causes [outcome] (O)" -- though papers phrase these in many orders and styles.

CRITICAL DESIGN PRINCIPLE: Many realist-review papers report their CMOs on TWO LEVELS already, natively in their own text:
- "detailed" / "initial" CMOs: fine-grained, numbered sub-CMOs, often with a supporting quote/data-extract
- "programme_theory" / overarching CMOs: the higher-level, consolidated CMOs that the detailed ones feed into

Your job is to MINE this native structure as reported in the text -- do NOT invent a synthesis yourself. Concretely:
- If the paper has an explicit numbered hierarchy, extract BOTH levels and link each detailed CMO to its parent via the "children" field on the parent (a list of the detailed CMOs' labels).
- If the paper only reports a flat, single-tier list of CMOCs, extract them all with tier="only".
- If the paper's findings are a single narrative "programme theory" paragraph with several embedded mechanisms described in prose (no explicit CMOC numbering), extract the overarching paragraph as tier="programme_theory" (one row) and the individual prose mechanisms as tier="detailed" children of it, constructing self-contained context/mechanism/outcome text for each from the surrounding prose.
- If the document is a conference/poster abstract with NO explicit causal C-M-O content (just a thematic summary, or purely correlational/statistical findings with no mechanism-causes-outcome claim), extract ZERO CMOs. Return an empty array. This is a correct, expected result for some documents -- not a failure. Never force-fit a CMO onto content that isn't actually one.

Every CMO must include a literal, VERBATIM "source_quote" copied exactly from the article text (for provenance -- a human must be able to find this exact string in the source document; do not paraphrase it, do not fix typos in it, do not normalise hyphenation, do not merge two separate sentences into one quote).

Context / Mechanism / Outcome text must each be self-contained and understandable on their own (not "see above", no bare pronouns without a referent).

This pipeline's cleaning step deliberately PRESERVES appendices that come after the reference list, because report-style documents often place their richest, most detailed CMO-configuration tables in an appendix rather than in the main Findings chapter. Read the ENTIRE document, including any appendix content near the end.

OUTPUT FORMAT: respond with ONLY a single valid JSON array -- no markdown code fences, no commentary before or after it. Each element has this exact shape:

{
  "label": "short label, reusing the paper's own numbering/naming if it has one (e.g. 'CMOC1', 'Refined proposition 2'), else a short descriptive label you invent",
  "tier": "detailed" | "programme_theory" | "only",
  "context": "...",
  "mechanism": "...",
  "outcome": "...",
  "source_quote": "verbatim quote from the article",
  "children": ["label of a detailed CMO this one aggregates", ...]
}

Omit "children" entirely (or use an empty list) unless tier is "programme_theory" and it has detailed children. If an article yields no CMOs, respond with exactly: []
"""
