# Clinical Condition Extraction from Longitudinal Patient Notes

This repository contains my submission for the **Clinical Condition Extraction from Longitudinal Patient Notes** assignment.

The goal of the project is to extract a structured summary of all clinically relevant conditions mentioned across multiple longitudinal notes for each patient, following the provided taxonomy and JSON schema.

---

## Project Structure

```
.
├── main.py                  # Main extraction pipeline
├── evaluate.py              # Local evaluation script
├── taxonomy.json            # Condition taxonomy and status definitions
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── report_draft.md          # Submission report
├── train_patients.json      # List of train patient IDs
├── dev_patients.json        # List of dev patient IDs
└── problem_statement.md     # Assignment description
```

> **Note:** Patient data (`train/`, `dev/`) and generated outputs (`train_output/`, `dev_output/`) are excluded from the repository.

---

## Setup

### 1. Create Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Set Environment Variables

The pipeline uses an **OpenAI-compatible API** and requires three environment variables:

**Windows PowerShell:**

```powershell
$env:OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
$env:OPENAI_API_KEY = "your_openrouter_api_key"
$env:OPENAI_MODEL = "your_model_name"
```

### API Provider — OpenRouter

I used [**OpenRouter**](https://openrouter.ai/) during development as the API provider. OpenRouter exposes an **OpenAI-compatible endpoint**, so the code works without any modification.

To use a different OpenAI-compatible provider, simply change the environment variables — no code changes needed.

---

## Usage

### Run on Training Data

```bash
python main.py --data-dir ./train --patient-list ./train_patients.json --output-dir ./train_output
```

### Run on Development Data

```bash
python main.py --data-dir ./dev --patient-list ./dev_patients.json --output-dir ./dev_output
```

### Optional Arguments

| Argument          | Description                          | Default         |
| ----------------- | ------------------------------------ | --------------- |
| `--taxonomy`      | Path to taxonomy file                | `taxonomy.json` |
| `--temperature`   | Model temperature                    | `0.1`           |
| `--delay`         | Delay between API calls (seconds)    | `35`            |
| `--patient-delay` | Delay between patients (seconds)     | `45`            |
| `--labels-dir`    | Path to labels for few-shot examples | `None`          |

## Output Format

One JSON file per patient is written to the output directory:

```json
{
  "patient_id": "patient_XX",
  "conditions": [
    {
      "condition_name": "Arterial hypertension",
      "category": "cardiovascular",
      "subcategory": "hypertensive",
      "status": "active",
      "onset": "2014",
      "evidence": [
        {
          "note_id": "text_0",
          "line_no": 12,
          "span": "Known arterial hypertension since 2014."
        }
      ]
    }
  ]
}
```

---

## Local Evaluation

Evaluate predictions against training labels:

```bash
python evaluate.py --preds ./train_output --labels ./train/labels --detailed
```

### Training Results

```
Patient           Prec    Rec     F1  StAcc  DtAcc   TP   FP   FN
----------------------------------------------------------------------
patient_06        0.88   0.82   0.85   0.93   0.29   14    2    3
patient_14        0.84   0.94   0.89   0.81   0.50   16    3    1
patient_16        0.82   0.75   0.78   0.78   0.17   18    4    6
patient_17        0.62   0.67   0.65   0.90   0.30   10    6    5
----------------------------------------------------------------------
OVERALL           0.79   0.79   0.79   0.84   0.31   58   15   15
```

---

## Approach

The pipeline is an **LLM-assisted clinical information extraction system** with rule-based post-processing.

### Pipeline Steps

1. **Load notes** — Read all `.md` files for each patient in chronological order
2. **Format** — Add line numbers to enable evidence extraction
3. **Extract** — Send notes to LLM via OpenRouter with taxonomy-aware prompt
4. **Parse** — Extract JSON from model response
5. **Post-process:**
   - Category correction using pattern-based rules
   - Duplicate merging across notes using token overlap
   - Filtering of symptoms, procedures, and non-conditions
   - Evidence line number correction
   - Onset date normalization
6. **Refine** — Second LLM pass for cleanup and consistency
7. **Save** — Write final JSON per patient

### Key Design Decisions

- **LLM for extraction** — clinical notes are varied and semi-structured; an LLM handles narrative text effectively
- **OpenRouter as provider** — provides access to multiple models through a single OpenAI-compatible endpoint
- **Post-processing** — raw LLM output needs deterministic cleanup for taxonomy compliance
- **Refinement pass** — second pass reduces duplicates and improves naming consistency
- **Embedded few-shot examples** — works without access to label files at test time
- **Regex-based category fixing** — generalizes to unseen conditions better than exact keyword matching

---

## Known Limitations

- Onset date extraction is the weakest component
- Naming variations may affect matching with gold labels
- ICU and infection-heavy notes can cause over-extraction
- Performance depends on the model provided at evaluation time

---

## Tech Stack

- **Language:** Python 3.10+
- **LLM Access:** OpenAI-compatible API via [OpenRouter](https://openrouter.ai/)
- **Dependencies:** `openai` Python package

---
