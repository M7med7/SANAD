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
         └─ Uploads: SLD (PDF/DXF, required); PV and inverter datasheets and the cable
            workbook (XLSX) are optional and make the review more precise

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

### Extraction: document text first, Gemini only for gaps

1. **Document text** is parsed first (PDF/DXF text layer): capacity, module count and power,
   modules per string, inverter count and mixed sizes, datasheet STC values (the column matching
   the SLD's module power), temperature coefficients, inverter DC/MPPT limits and AC rating.
   Printed values always win.
2. **Gemini** is called only when required fields are still missing (mainly scanned drawings),
   and only for those fields: native PDF input (max 3 pages), minimal thinking, JSON-schema output,
   60 s timeout, results cached per file.
3. **Gap filling** (`core/fill_gaps.py`): values derived exactly from others (strings = modules ÷
   modules per string, capacity = modules × Wp, ...), then typical engineering values for anything
   still empty. Typical values are named on the confirmation step and in the report.

Measured on the System 1 SLD: text parsing reads 7/7 fields in under a second with no API call.
Forcing Gemini for all 7 fields: 762 tokens, about 35 s, 7/7 correct (the previous image-based
prompt used 9,115 tokens, took 488 s and read 2/7 correctly).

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
| `GOOGLE_API_KEY` | optional | Gemini API key, used only for fields the document text lacks |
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
  ai_extract.py              Lean Gemini extraction of missing fields
  fill_gaps.py               Derived and typical values so no input is empty
  gemini_client.py           Gemini access, model selection, error handling
  access.py                  Optional APP_PASSWORD gate
  parsers/ac_cable_sizing.py AC cable workbook parser
  pipelines/                 extraction, analysis, report, BoM
  weather.py                 Open-Meteo climate data
  state.py, theme.py, ui_components.py
tests/                       pytest suite and sample inputs
data/pdfs/                   Sample project drawings
```
