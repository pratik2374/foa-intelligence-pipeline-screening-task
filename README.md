# FOA Ingestion & Semantic Tagging
*GSoC 2026 — ISSR4 Screening Task*

---

## Run

```bash
pip install -r requirements.txt
python main.py --url "<FOA_URL>" --out_dir ./out
```

**Example:**
```bash
python main.py --url "https://www.grants.gov/search-results-detail/361071" --out_dir ./out
```

Produces `out/foa.json` and `out/foa.csv`.

---

## Deliverables

| File | Description |
|---|---|
| `main.py` | Full pipeline: ingest → extract → tag → export |
| `requirements.txt` | Dependencies |
| `out/foa.json` | Sample output — human trafficking FOA (Grants.gov) |
| `out/foa.csv` | Same record, flat CSV format |
| `FOA_Pipeline_Design_and_Exploration.ipynb` | Design process, failure analysis, evaluation [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12G-7rBN-_F2us3CwBWZ36EEPCeA41YsU?usp=sharing) |

---

## What it does

Given any Grants.gov or NSF funding opportunity URL, the pipeline:

1. **Ingests** — Grants.gov uses the v1 POST API directly; NSF pages are scraped with BeautifulSoup, with PDF solicitation documents extracted as a fallback
2. **Extracts** — title, agency, open/close dates (normalized to ISO 8601), eligibility, description, award range, source URL
3. **Tags** — applies ontology-based semantic labels across four axes: research domains, methods, populations, and sponsor themes
4. **Exports** — `foa.json` (full nested record) and `foa.csv` (flattened single row)

---

## Sources supported

| Source | Method |
|---|---|
| `grants.gov/search-results-detail/<id>` | v1 POST API (`fetchOpportunity`) |
| `simpler.grants.gov/opportunity/<uuid>` | Resolves to grants.gov ID, then API |
| `nsf.gov/funding/opportunities/<slug>` | HTML scrape + solicitation page fallback + PDF extraction |

---

## Tagging design

Tags are applied using a four-axis controlled ontology:

| Axis | Question answered | Example tags |
|---|---|---|
| `research_domains` | What field of science? | `health_biomedical`, `computer_science`, `social_sciences` |
| `methods` | How is research done? | `computational`, `longitudinal`, `qualitative` |
| `populations` | Who is studied or served? | `underserved_communities`, `rural`, `youth_children` |
| `sponsor_themes` | What is the funder's goal? | `equity_inclusion`, `capacity_building`, `innovation` |

The tagger uses word-boundary regex (`\b`) and checks every occurrence of each keyword with `re.finditer()` — not just the first. A negation check suppresses keywords that appear inside exclusion clauses (e.g. "other than institutions of higher education" in an eligibility section should not fire the `education` tag).

---

## Sample output

```json
{
  "foa_id": "O-OVC-2025-172524",
  "title": "OVC FY25 Enhanced Collaborative Model Task Force to Combat Human Trafficking",
  "agency": "Office for Victims of Crime",
  "open_date": "2025-12-30",
  "close_date": "2026-03-11",
  "award_range": { "min": 700000, "max": 1000000 },
  "tags": {
    "research_domains": ["social_sciences"],
    "methods": [],
    "populations": ["underserved_communities", "women", "minority"],
    "sponsor_themes": ["capacity_building", "community_engagement", "equity_inclusion"]
  }
}
```

---

## Design notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12G-7rBN-_F2us3CwBWZ36EEPCeA41YsU?usp=sharing)

The notebook documents the full design process behind `main.py` — including
a naive first pass, the failures it produced on a real FOA, how those failures
were diagnosed and fixed, and approaches explored beyond the required deliverable
(weighted tagging, sentence-transformer embeddings, LLM classification, and a
7-FOA evaluation with precision/recall metrics).


