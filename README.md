# Mental Wellness Crisis Response Prototype

## 1. Overview
CLI prototype and manual for a mental wellness crisis response pipeline (`generate`, `audit`, `both`) featuring deterministic guardrails, metadata-filtered RAG with provenance, checkpoint/resume with SHA-256 and TTL checks, and a 100-point rubric + hard-fail gate evaluator.

## 2. Setup & Run
pip install -r requirements.txt
PYTHONPATH=src python -m crisis_pipeline.cli --mode both --query "Hostel student having severe panic and distress" --role warden --location hostel_b
PYTHONPATH=src pytest -v

## 3. CLI Modes & Flags
- `--mode`: `generate` | `audit` | `both`
- `--trace-id`, `--query`, `--role`, `--location`
- `--sop-file`, `--roster-file`, `--checkpoint-file`
- `--no-resume`, `--strict-gates`

## 4. RAG, Audit & Fallback
- Filters chunks by `approval_status == "APPROVED"`, active date window, `role`, and `chapter_id`.
- Preserves provenance (`doc_id`, `doc_version`, `chapter_id`, `section_heading`, `page_number`).
- Falls back to safe guidance and emergency contacts (`14416` / `112`) on missing evidence or blocked outputs.
