# Strategy corpus

Markdown docs in this directory get chunked, embedded, and stored in
pgvector by `fpl-assistant-ingest` (see `fpl_assistant/rag/ingest.py`).

- `scoring-rules.md` -- current-season scoring rules, cross-checked against
  the live FPL Draft API's `bootstrap-static` settings (draft and classic
  FPL share the same scoring engine), not just recalled from memory.
- `gameweek-strategy.md` -- captaincy, taking hits, differentials, fixture
  swings.
- `chip-strategy.md` -- wildcard, free hit, bench boost, triple captain.
- `blanks-doubles.md` -- blank/double gameweeks and their planning impact.

These are original write-ups of well-established FPL strategy concepts,
not copied from any single source. Historical captaincy/differential
*case-study* articles (ARCHITECTURE.md section 3) are still a good
addition later, but need picking real examples rather than general
guidance, which is out of scope for this pass.
