# SANAD — PV Design Review Platform

**SANAD (Smart Automated Network for Auditing and Design Compliance)** reviews early-stage
photovoltaic designs before procurement and construction. Upload the single-line diagram,
module and inverter datasheets, and the AC cable sizing workbook; SANAD extracts the
electrical parameters, pulls 10 years of site climate data, runs IEC / SEC design checks,
and exports a PDF review report and a Bill of Materials.

🏆 1st place, Energy Track — Futurethon 2026.

---

## How it works

```
Stage 1  Site + documents
         ├─ Open-Meteo geocoding and 10-year archive → Tmin, Tmax, max wind gust
         └─ Uploads: SLD (PDF/DXF), PV datasheet(s), inverter datasheet(s), cable workbook (XLSX)

Stage 2  Extraction → Confirm values → Analysis → Outputs
         ├─ Google Gemini Vision reads SLD and datasheets (core/pipelines/extraction_pipeline.py)
         ├─ Document-text parser fills gaps, or reads everything
         │  when Gemini is unavailable                       (core/text_extract.py, document_extractor.py)
         ├─ Structured parser reads the AC cable workbook   (core/parsers/ac_cable_sizing.py)
         ├─ "Confirm design values": every value editable, blanks flagged
         ├─ Engineering checks + standards scoring          (core/pipelines/analysis_pipeline.py)
         └─ PDF report and BoM                               (core/pipelines/report_generator.py, bom_*.py)
```

All formulas live in [`core/pv_calcs.py`](core/pv_calcs.py) and are unit-tested.

### Extraction without AI

If no Gemini key is set, the key is rejected, or the API is down, SANAD reads the same
fields from the documents' text: system capacity, module count and power, modules per
string (from per-inverter module/string totals), inverter count and mixed sizes
(`10*(150) KW 1*(100) KW`), module datasheet STC values (the column matching the SLD's
module power), temperature coefficients, and inverter DC/MPPT limits and AC rating.
Values that cannot be read, or are ambiguous, are left blank on the confirmation step
for the user to fill; nothing is guessed. Scanned (image-only) PDFs contain no text and
need Gemini.

## Engineering checks

| Check | Method | Limit |
|---|---|---|
| Max string voltage (cold) | `Voc × (1 + β(Tmin − 25)) × modules`, cell = ambient Tmin (sunrise) | ≤ inverter DC max, warn < 5 % margin (IEC 62548) |
| MPPT window, hot | NOCT cell temperature `Tamb + (NOCT − 20)/800 × 1000`, Vmp coeff −0.37 %/°C | ≥ MPPT min |
| MPPT window, cold | Vmp at Tmin | ≤ MPPT max |
| DC/AC ratio | DC capacity (SLD, or Pmax × modules) ÷ (inverter AC × count) | 1.0 – 1.3 |
| AC voltage drop | Per run, recomputed as `Z·I·L / (10·V·n)` and compared to the workbook | inverter→combiner ≤ 3 %, combiner→MDB ≤ 1.5 % |
| Wind (screening) | Gust dynamic pressure `0.613·v²` vs module design load (2400 Pa ÷ 1.5) | ≤ 1600 Pa |
| Site | Coastal (IEC 61701 / ISO 12944 C5), high temperature derating | advisory |

Items SANAD cannot verify from the uploaded documents (protection coordination,
anti-islanding certification) are reported as **NOT CHECKED**, never as passed.

## Run locally

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your Gemini key in .env
streamlit run app.py
```

Get a Gemini API key at <https://aistudio.google.com/apikey>.

| Variable | Required | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | recommended | Gemini API key; without it SANAD reads document text only |
| `GEMINI_MODEL` | no | Force a model ID; by default SANAD picks the newest supported Flash model the key can use |
| `APP_PASSWORD` | no | If set, visitors must enter it before using the app (protects your API quota on a public URL) |
| `LOW_AI_MODE` | no | `true` fills missing fields from PDF text before relying on AI |

## Tests

```bash
pip install pytest
pytest
```

Tests cover the formulas (hand-calculated expected values), every analysis check, and the
cable workbook parser against `tests/AC Cable_Sizing_Equations.xlsx`.

## Deploy (Streamlit Community Cloud)

1. Push this repository to GitHub.
2. At <https://share.streamlit.io> choose **Create app → Deploy a public app from GitHub**,
   select the repository, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets** add:
   ```toml
   GOOGLE_API_KEY = "your-key"
   APP_PASSWORD = "an-access-code"   # optional but recommended
   ```
4. Deploy. Secrets stay server-side; they are never sent to the browser.

## Limitations

- Extraction quality depends on the drawings; always confirm extracted values in the debug panel.
- The wind check is a screening check (no pressure coefficients or return period); structural
  design must follow SBC 301.
- DC voltage drop is only checked when the cable workbook provides it.
- SANAD supports engineering review; it does not replace detailed design, manufacturer
  verification, or authority approval.

## Project structure

```
app.py                       Streamlit entry point (Stage 1 UI)
core/
  stage2.py                  Stage 2 UI: extraction, results, exports
  pv_calcs.py                Pure engineering formulas
  text_extract.py            Deterministic extraction from PDF/DXF text
  gemini_client.py           Gemini access, model selection, error handling
  access.py                  Optional APP_PASSWORD gate
  parsers/ac_cable_sizing.py AC cable workbook parser
  pipelines/                 extraction, analysis, report, BoM
  weather.py                 Open-Meteo climate data
  state.py, theme.py, ui_components.py
tests/                       pytest suite and sample inputs
data/pdfs/                   Sample project drawings
```
