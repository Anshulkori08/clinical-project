#!/usr/bin/env python3
"""
Clinical Condition Extraction - Improved Pipeline
"""

import argparse
import json
import os
import sys
import re
import time
import logging

try:
    from openai import OpenAI
except ImportError:
    sys.exit("Run: pip install openai")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("clinical")


def load_taxonomy(path):
    with open(path, "r", encoding="utf-8") as f:
        tax = json.load(f)
    valid_cats = {k: list(v["subcategories"].keys()) for k, v in tax["condition_categories"].items()}
    valid_statuses = set(tax["status_values"].keys())
    return valid_cats, valid_statuses, tax


# ══════════════════════════════════════════════════════════════
#  COMPREHENSIVE PROMPT — Tuned to match gold label style
# ══════════════════════════════════════════════════════════════

EXTRACT_PROMPT = """You are a clinical NLP system. Extract ALL medical conditions from the clinical note below. Return valid JSON only.

CATEGORIES (use exactly these keys):
cancer: primary_malignancy, metastasis, pre_malignant, benign, cancer_of_unknown_primary
cardiovascular: coronary, hypertensive, rhythm, vascular, structural, inflammatory_vascular
infectious: bacterial, viral, fungal, parasitic, spirochetal
metabolic_endocrine: diabetes, thyroid, genetic_metabolic, nutritional_deficiency, lipid, adrenal, pituitary
neurological: cerebrovascular, traumatic, seizure, functional, degenerative, neuromuscular
pulmonary: obstructive, acute_respiratory, structural, occupational, cystic
gastrointestinal: hepatic, biliary, upper_gi, lower_gi, inflammatory_bowel, functional_gi
renal: renal_failure, structural, glomerular, renovascular
hematological: cytopenia, coagulation, hemoglobinopathy
immunological: immunodeficiency, allergic, autoimmune, autoinflammatory, complement_deficiency
musculoskeletal: fracture, degenerative, crystal_arthropathy, connective_tissue_disorder
toxicological: poisoning, environmental_exposure
dental_oral: dental, temporomandibular

CLASSIFICATION RULES:
- Pneumonia/bacteremia/sepsis/urosepsis/empyema/UTI → infectious.bacterial
- Each named bacterium with infection = SEPARATE entry (e.g., "Pseudomonas aeruginosa bacteremia" and "Staphylococcus capitis bacteremia" are 2 entries)
- Aspergillosis/Aspergillus/candidiasis → infectious.fungal
- COVID-19/hepatitis B or C → infectious.viral
- Anemia/thrombocytopenia/lymphopenia/pancytopenia/neutropenia/lymphocytopenia → hematological.cytopenia
- Coagulopathy/DIC → hematological.coagulation
- DVT/thrombophlebitis/dissection/pseudoaneurysm/aneurysm/atherosclerosis/PAD → cardiovascular.vascular
- Arterial hypertension → cardiovascular.hypertensive
- Atrial fibrillation/flutter/tachycardia/bradycardia/bundle branch block → cardiovascular.rhythm
- Cardiomegaly/foramen ovale (PFO)/valve disease/chamber enlargement/cardiomyopathy → cardiovascular.structural
- Coronary artery disease/myocardial infarction/angina → cardiovascular.coronary
- ARDS/acute respiratory failure → pulmonary.acute_respiratory
- Pleural effusion/pneumothorax/pulmonary granuloma → pulmonary.structural
- Sleep apnea/COPD/asthma → pulmonary.obstructive
- Subarachnoid hemorrhage/cerebral infarct/stroke/cerebral edema/vasospasm → neurological.cerebrovascular
- TBI/subdural hematoma/skull fracture → neurological.traumatic
- ICU-acquired weakness/critical illness polyneuropathy/myopathy → neurological.neuromuscular
- Hearing loss/hypacusis → neurological.functional
- Nerve palsy/aphasia/dysarthria → neurological.functional
- Maxillary fracture/facial fracture/rib fracture → musculoskeletal.fracture
- Degenerative spine/osteoarthritis/osteoporosis → musculoskeletal.degenerative
- Hepatic cyst/hepatomegaly/hepatosplenomegaly/steatosis/cirrhosis → gastrointestinal.hepatic
- Polyposis coli/diverticulosis → gastrointestinal.lower_gi
- Hay fever/allergic rhinitis → immunological.allergic
- Rheumatoid arthritis/ITP → immunological.autoimmune
- Renal cyst/hydronephrosis → renal.structural
- Chronic kidney disease → renal.renal_failure
- Propofol infusion syndrome → toxicological.poisoning

NAMING RULES:
- Use standard medical terminology matching how conditions appear in diagnosis lists
- Use "Recurrent [condition]" NOT "[condition] recurrence"
- Include anatomical site and laterality: "Bilateral internal carotid artery dissection"
- Include organism: "Pseudomonas aeruginosa bacteremia"
- Keep parenthetical clarifications: "Pulmonary aspergillosis (Aspergillus fumigatus)"
- For enlargement: "Left ventricular and left atrial enlargement" (combine if both mentioned together)
- Separate entry per metastatic site
- Separate entry per distinct infection/organism

WHAT TO EXTRACT:
- All diagnoses (primary, secondary, comorbidities)
- All conditions in "Other Diagnoses" and "Medical History" sections
- Structural/imaging findings that are clinically significant (cardiomegaly, hepatosplenomegaly, pleural effusion, calcified granuloma, chamber enlargement, foramen ovale)
- Named infections with specific organisms
- Hearing loss (hypacusis)
- ICU-acquired weakness / critical illness polyneuropathy

DO NOT EXTRACT:
- Symptoms only (pain, cough, fever, nausea, headache, weakness as symptom)
- Procedures/surgeries (appendectomy, stenting, shunt placement) — unless they ARE a condition
- Lab values (elevated CRP, leukocytosis) unless they represent a hematological condition
- Medications or treatment side effects (mucositis, radiodermatitis, lymphedema from radiation)
- Lifestyle factors (smoking, alcohol, obesity)
- Mental health (anxiety, depression, insomnia) unless specifically diagnosed
- Pressure sores/decubitus ulcers
- Vague imaging findings (micronodule, underventilated)

STATUS: active (confirmed, current, chronic, worsening, recurrent), resolved (past, remission, history of, status post), suspected (possible, rule out, suggestive)
- Use status as of the LATEST note mentioning the condition
- Conditions in "Medical History" section → usually "resolved" unless also in active diagnoses

ONSET DATE:
- Priority 1: Stated date ("first diagnosis: 03/2021" → "March 2021")
- Priority 2: Date from note header/encounter where first documented
- Priority 3: Relative dates converted ("since mid-December" in Jan 2017 note → "December 2016")
- Format: "March 2014" or "16 March 2026" or "2014" or null
- Convert DD.MM.YYYY → "D Month YYYY", MM/YYYY → "Month YYYY", YYYY-MM → "Month YYYY"
- Look for dates near diagnosis mentions: "ED 03.01.2021", "since 2019", "known since 03/2020"

OUTPUT FORMAT:
{"patient_id":"...","conditions":[{"condition_name":"...","category":"...","subcategory":"...","status":"...","onset":"...or null","evidence":[{"note_id":"...","line_no":1,"span":"exact text from note"}]}]}"""


REFINE_PROMPT = """You are a clinical NLP system. Review and refine this condition list. Return valid JSON only.

TASKS:
1. MERGE exact duplicates (same condition, different wording) — keep the most standard medical name
2. FIX categories using the taxonomy rules
3. REMOVE non-conditions (symptoms, procedures, lab values, lifestyle, side effects, obesity, pressure sores)
4. FIX onset dates to format: "Month YYYY" or "D Month YYYY" or "YYYY" or null
5. Ensure each named organism infection is a SEPARATE entry
6. Ensure each metastatic site is a SEPARATE entry
7. Use "Recurrent X" not "X recurrence"
8. DO NOT remove clinically significant findings: cardiomegaly, hepatosplenomegaly, chamber enlargement, foramen ovale, hearing loss, granuloma, etc.
9. DO NOT remove ICU-acquired weakness or critical illness polyneuropathy
10. Ensure status reflects latest mention (Medical History only → resolved; active diagnosis list → active)

Return: {"patient_id":"...","conditions":[...]}"""


# ══════════════════════════════════════════════════════════════
#  FEW-SHOT FROM LABELS
# ══════════════════════════════════════════════════════════════

def load_few_shot(labels_dir):
    """Load training examples for few-shot, show diverse conditions."""
    if not labels_dir or not os.path.isdir(labels_dir):
        for p in ["./train/labels", "../train/labels", "./data/train/labels"]:
            if os.path.isdir(p):
                labels_dir = p
                break
    if not labels_dir or not os.path.isdir(labels_dir):
        return ""

    files = sorted([f for f in os.listdir(labels_dir) if f.endswith(".json")])
    if not files:
        return ""

    lines = ["\n\nEXAMPLES (match this naming style exactly):"]
    
    for fname in files[:3]:  # Use up to 3 training examples
        with open(os.path.join(labels_dir, fname), "r") as f:
            ex = json.load(f)
        
        pid = ex.get("patient_id", fname[:-5])
        lines.append(f"\n{pid}:")
        for c in ex.get("conditions", [])[:8]:
            onset_str = c.get("onset", "null") or "null"
            ev_summary = ""
            if c.get("evidence"):
                ev = c["evidence"][0]
                span = ev.get("span", "")[:80]
                ev_summary = f' | evidence: "{span}..."'
            lines.append(
                f'  - "{c["condition_name"]}" → {c["category"]}.{c["subcategory"]} | '
                f'{c["status"]} | onset: {onset_str}{ev_summary}'
            )

    logger.info(f"  Loaded few-shot from {len(files)} label files")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════
#  NOTE LOADING
# ══════════════════════════════════════════════════════════════

def load_notes(data_dir, patient_id):
    d = os.path.join(data_dir, patient_id)
    if not os.path.isdir(d):
        return []
    notes = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".md"):
            with open(os.path.join(d, f), "r", encoding="utf-8") as fh:
                content = fh.read()
            notes.append({"note_id": f.replace(".md", ""), "lines": content.split("\n")})
    return notes


def format_note(note):
    parts = [f"=== NOTE: {note['note_id']} ==="]
    for i, line in enumerate(note["lines"], 1):
        parts.append(f"[{i}] {line}")
    return "\n".join(parts)


def try_parse_json(text):
    try:
        return json.loads(text)
    except:
        pass
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except:
            pass
    # Try to fix common JSON issues
    if text:
        cleaned = text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        try:
            return json.loads(cleaned)
        except:
            pass
    return None


# ══════════════════════════════════════════════════════════════
#  LLM CALL
# ══════════════════════════════════════════════════════════════

class TokenTracker:
    def __init__(self):
        self.calls = 0
        self.tokens = 0

    def add(self, usage):
        self.calls += 1
        if usage:
            self.tokens += getattr(usage, "prompt_tokens", 0) + getattr(usage, "completion_tokens", 0)


def call_llm(client, model, sys_msg, user_msg, temp, tracker, max_retries=5):
    for attempt in range(max_retries):
        try:
            try:
                r = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg}
                    ],
                    temperature=temp,
                    max_tokens=4096,
                    response_format={"type": "json_object"},
                )
            except Exception as inner:
                if any(x in str(inner).lower() for x in ["response_format", "not supported", "parameter"]):
                    r = client.chat.completions.create(
                        model=model,
                        messages=[
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": user_msg}
                        ],
                        temperature=temp,
                        max_tokens=4096,
                    )
                else:
                    raise inner

            tracker.add(r.usage)
            parsed = try_parse_json(r.choices[0].message.content.strip())
            if parsed:
                return parsed
            logger.warning(f"    Failed to parse JSON, attempt {attempt + 1}")
            time.sleep(10)

        except Exception as e:
            err = str(e).lower()
            if "413" in err or "too large" in err:
                return {"_413": True}
            if any(x in err for x in ["429", "rate", "quota", "too many"]):
                wait = min(120, 30 * (attempt + 1))
                logger.info(f"    Rate limited. Waiting {wait}s...")
                time.sleep(wait)
            else:
                logger.warning(f"    Error: {str(e)[:100]}. Waiting 30s...")
                time.sleep(30)
    return None


# ══════════════════════════════════════════════════════════════
#  CATEGORY FIXER (comprehensive keyword-based)
# ══════════════════════════════════════════════════════════════

CAT_FIXES = {
    # Infectious - bacterial
    "pneumonia": ("infectious", "bacterial"),
    "aspiration pneumonia": ("infectious", "bacterial"),
    "bilateral pneumonia": ("infectious", "bacterial"),
    "bacteremia": ("infectious", "bacterial"),
    "sepsis": ("infectious", "bacterial"),
    "urosepsis": ("infectious", "bacterial"),
    "ventriculitis": ("infectious", "bacterial"),
    "pseudomonas": ("infectious", "bacterial"),
    "staphylococcus": ("infectious", "bacterial"),
    "enterococcus": ("infectious", "bacterial"),
    "klebsiella": ("infectious", "bacterial"),
    "e. coli": ("infectious", "bacterial"),
    "escherichia": ("infectious", "bacterial"),
    "empyema": ("infectious", "bacterial"),
    "catheter-associated infection": ("infectious", "bacterial"),
    "catheter infection": ("infectious", "bacterial"),
    "line infection": ("infectious", "bacterial"),
    "urinary tract infection": ("infectious", "bacterial"),
    "osteomyelitis": ("infectious", "bacterial"),
    "abscess": ("infectious", "bacterial"),
    "meningitis": ("infectious", "bacterial"),

    # Infectious - fungal
    "aspergillosis": ("infectious", "fungal"),
    "aspergillus": ("infectious", "fungal"),
    "candidiasis": ("infectious", "fungal"),
    "candida": ("infectious", "fungal"),

    # Infectious - viral
    "covid-19": ("infectious", "viral"),
    "covid": ("infectious", "viral"),
    "sars-cov-2": ("infectious", "viral"),
    "hepatitis b": ("infectious", "viral"),
    "hepatitis c": ("infectious", "viral"),
    "hepatitis": ("infectious", "viral"),
    "influenza": ("infectious", "viral"),

    # Hematological
    "anemia": ("hematological", "cytopenia"),
    "anaemia": ("hematological", "cytopenia"),
    "thrombocytopenia": ("hematological", "cytopenia"),
    "pancytopenia": ("hematological", "cytopenia"),
    "lymphopenia": ("hematological", "cytopenia"),
    "lymphocytopenia": ("hematological", "cytopenia"),
    "neutropenia": ("hematological", "cytopenia"),
    "leukopenia": ("hematological", "cytopenia"),
    "bicytopenia": ("hematological", "cytopenia"),
    "coagulopathy": ("hematological", "coagulation"),
    "disseminated intravascular": ("hematological", "coagulation"),

    # Cardiovascular - vascular
    "deep vein thrombosis": ("cardiovascular", "vascular"),
    "dvt": ("cardiovascular", "vascular"),
    "thrombophlebitis": ("cardiovascular", "vascular"),
    "dissection": ("cardiovascular", "vascular"),
    "pseudoaneurysm": ("cardiovascular", "vascular"),
    "aneurysm": ("cardiovascular", "vascular"),
    "atherosclerosis": ("cardiovascular", "vascular"),
    "peripheral artery disease": ("cardiovascular", "vascular"),
    "peripheral vascular": ("cardiovascular", "vascular"),
    "carotid artery dissection": ("cardiovascular", "vascular"),
    "internal carotid artery dissection": ("cardiovascular", "vascular"),
    "aortic dissection": ("cardiovascular", "vascular"),
    "iliac artery": ("cardiovascular", "vascular"),
    "varices": ("cardiovascular", "vascular"),
    "varicose": ("cardiovascular", "vascular"),
    "embolism": ("cardiovascular", "vascular"),
    "pulmonary embolism": ("cardiovascular", "vascular"),

    # Cardiovascular - hypertensive
    "arterial hypertension": ("cardiovascular", "hypertensive"),
    "hypertension": ("cardiovascular", "hypertensive"),
    "hypertensive": ("cardiovascular", "hypertensive"),

    # Cardiovascular - rhythm
    "atrial fibrillation": ("cardiovascular", "rhythm"),
    "atrial flutter": ("cardiovascular", "rhythm"),
    "tachycardia": ("cardiovascular", "rhythm"),
    "bradycardia": ("cardiovascular", "rhythm"),
    "bundle branch block": ("cardiovascular", "rhythm"),
    "arrhythmia": ("cardiovascular", "rhythm"),

    # Cardiovascular - structural
    "cardiomegaly": ("cardiovascular", "structural"),
    "foramen ovale": ("cardiovascular", "structural"),
    "patent foramen ovale": ("cardiovascular", "structural"),
    "persistent foramen ovale": ("cardiovascular", "structural"),
    "pfo": ("cardiovascular", "structural"),
    "aortic sclerosis": ("cardiovascular", "structural"),
    "ventricular enlargement": ("cardiovascular", "structural"),
    "atrial enlargement": ("cardiovascular", "structural"),
    "left ventricular": ("cardiovascular", "structural"),
    "left atrial": ("cardiovascular", "structural"),
    "right ventricular": ("cardiovascular", "structural"),
    "right atrial": ("cardiovascular", "structural"),
    "hypokinesia": ("cardiovascular", "structural"),
    "cardiomyopathy": ("cardiovascular", "structural"),
    "valve": ("cardiovascular", "structural"),
    "mitral": ("cardiovascular", "structural"),
    "tricuspid": ("cardiovascular", "structural"),
    "myocarditis": ("cardiovascular", "structural"),

    # Cardiovascular - coronary
    "coronary artery disease": ("cardiovascular", "coronary"),
    "coronary sclerosis": ("cardiovascular", "coronary"),
    "myocardial infarction": ("cardiovascular", "coronary"),
    "angina": ("cardiovascular", "coronary"),

    # Neurological - cerebrovascular
    "subarachnoid hemorrhage": ("neurological", "cerebrovascular"),
    "subarachnoid haemorrhage": ("neurological", "cerebrovascular"),
    "cerebrovascular accident": ("neurological", "cerebrovascular"),
    "stroke": ("neurological", "cerebrovascular"),
    "cerebral infarct": ("neurological", "cerebrovascular"),
    "cerebral edema": ("neurological", "cerebrovascular"),
    "cerebral oedema": ("neurological", "cerebrovascular"),
    "vasospasm": ("neurological", "cerebrovascular"),
    "cerebral vasospasm": ("neurological", "cerebrovascular"),
    "intracerebral hemorrhage": ("neurological", "cerebrovascular"),
    "infarct": ("neurological", "cerebrovascular"),
    "ischemic stroke": ("neurological", "cerebrovascular"),

    # Neurological - traumatic
    "traumatic brain injury": ("neurological", "traumatic"),
    "subdural hematoma": ("neurological", "traumatic"),
    "subdural haematoma": ("neurological", "traumatic"),
    "skull fracture": ("neurological", "traumatic"),
    "open head injury": ("neurological", "traumatic"),
    "head injury": ("neurological", "traumatic"),
    "epidural hematoma": ("neurological", "traumatic"),
    "diffuse axonal": ("neurological", "traumatic"),

    # Neurological - functional
    "nerve palsy": ("neurological", "functional"),
    "facial nerve": ("neurological", "functional"),
    "disc swelling": ("neurological", "functional"),
    "hearing loss": ("neurological", "functional"),
    "hypacusis": ("neurological", "functional"),
    "aphasia": ("neurological", "functional"),
    "dysarthria": ("neurological", "functional"),

    # Neurological - neuromuscular
    "icu-acquired weakness": ("neurological", "neuromuscular"),
    "critical illness polyneuropathy": ("neurological", "neuromuscular"),
    "critical illness myopathy": ("neurological", "neuromuscular"),
    "critical illness poly": ("neurological", "neuromuscular"),

    # Pulmonary
    "ards": ("pulmonary", "acute_respiratory"),
    "acute respiratory distress": ("pulmonary", "acute_respiratory"),
    "acute respiratory failure": ("pulmonary", "acute_respiratory"),
    "respiratory failure": ("pulmonary", "acute_respiratory"),
    "pleural effusion": ("pulmonary", "structural"),
    "pneumothorax": ("pulmonary", "structural"),
    "pulmonary granuloma": ("pulmonary", "structural"),
    "calcified granuloma": ("pulmonary", "structural"),
    "calcified pulmonary": ("pulmonary", "structural"),
    "interstitial lung": ("pulmonary", "structural"),
    "pulmonary fibrosis": ("pulmonary", "structural"),
    "sleep apnea": ("pulmonary", "obstructive"),
    "copd": ("pulmonary", "obstructive"),

    # Gastrointestinal
    "hepatic steatosis": ("gastrointestinal", "hepatic"),
    "hepatosplenomegaly": ("gastrointestinal", "hepatic"),
    "hepatomegaly": ("gastrointestinal", "hepatic"),
    "hepatic cyst": ("gastrointestinal", "hepatic"),
    "liver cyst": ("gastrointestinal", "hepatic"),
    "cirrhosis": ("gastrointestinal", "hepatic"),
    "steatosis": ("gastrointestinal", "hepatic"),
    "hepatopathy": ("gastrointestinal", "hepatic"),
    "polyposis": ("gastrointestinal", "lower_gi"),
    "polyposis coli": ("gastrointestinal", "lower_gi"),
    "diverticulosis": ("gastrointestinal", "lower_gi"),
    "cholelithiasis": ("gastrointestinal", "biliary"),
    "cholestasis": ("gastrointestinal", "biliary"),

    # Renal
    "renal cyst": ("renal", "structural"),
    "kidney cyst": ("renal", "structural"),
    "chronic kidney disease": ("renal", "renal_failure"),
    "renal failure": ("renal", "renal_failure"),
    "renal insufficiency": ("renal", "renal_failure"),

    # Immunological
    "hay fever": ("immunological", "allergic"),
    "allergic rhinitis": ("immunological", "allergic"),
    "rheumatoid arthritis": ("immunological", "autoimmune"),

    # Musculoskeletal
    "degenerative spine": ("musculoskeletal", "degenerative"),
    "degenerative changes": ("musculoskeletal", "degenerative"),
    "osteoarthritis": ("musculoskeletal", "degenerative"),
    "osteoporosis": ("musculoskeletal", "degenerative"),
    "osteopenia": ("musculoskeletal", "degenerative"),
    "degenerative cervical": ("musculoskeletal", "degenerative"),
    "spondylosis": ("musculoskeletal", "degenerative"),
    "maxillary fracture": ("musculoskeletal", "fracture"),
    "facial fracture": ("musculoskeletal", "fracture"),
    "rib fracture": ("musculoskeletal", "fracture"),
    "orbital fracture": ("musculoskeletal", "fracture"),
    "nasal fracture": ("musculoskeletal", "fracture"),
    "zygomatic fracture": ("musculoskeletal", "fracture"),

    # Toxicological
    "propofol infusion syndrome": ("toxicological", "poisoning"),

    # Cancer
    "liposarcoma": ("cancer", "primary_malignancy"),
    "myxoid liposarcoma": ("cancer", "primary_malignancy"),
    "carcinoma": ("cancer", "primary_malignancy"),
    "melanoma": ("cancer", "primary_malignancy"),
    "glioblastoma": ("cancer", "primary_malignancy"),
    "myeloma": ("cancer", "primary_malignancy"),
    "lymphoma": ("cancer", "primary_malignancy"),
    "leukemia": ("cancer", "primary_malignancy"),
    "leukaemia": ("cancer", "primary_malignancy"),
    "adenocarcinoma": ("cancer", "primary_malignancy"),
}


def fix_cat(c, valid_cats):
    name = c.get("condition_name", "").lower()
    cat = c.get("category", "")
    sub = c.get("subcategory", "")

    # Check if current assignment is valid first
    current_valid = cat in valid_cats and sub in valid_cats.get(cat, [])

    # Try keyword fixes - longer keywords first for specificity
    sorted_fixes = sorted(CAT_FIXES.items(), key=lambda x: -len(x[0]))
    for kw, (cc, cs) in sorted_fixes:
        if kw in name and cc in valid_cats and cs in valid_cats.get(cc, []):
            # Only override if current is invalid OR keyword is very specific
            if not current_valid or len(kw) > 8:
                c["category"], c["subcategory"] = cc, cs
                return c
            # If current is valid but different, prefer the keyword fix for known problem areas
            if (cat, sub) != (cc, cs):
                c["category"], c["subcategory"] = cc, cs
                return c

    return c


# ══════════════════════════════════════════════════════════════
#  BLACKLIST — Only truly unwanted items
# ══════════════════════════════════════════════════════════════

BLACKLIST_EXACT = {
    "dysphagia", "odynophagia", "xerostomia", "pain", "cough", "fever",
    "fatigue", "nausea", "vomiting", "headache", "dizziness", "numbness",
    "taste disturbance", "dysgeusia", "weight loss", "hoarseness",
    "mucositis", "radiodermatitis", "lymphedema", "lagophthalmos",
    "anxiety", "depression", "insomnia",
    "nicotine dependence", "smoking", "alcohol abuse", "tobacco use",
    "obesity", "obese", "overweight",
    "pressure sore", "pressure ulcer", "decubitus", "decubitus ulcer",
    "elevated crp", "elevated wbc", "leukocytosis",
    "malnutrition",
}

BLACKLIST_STARTSWITH = [
    "status post ", "s/p ", "history of appendectomy",
    "history of cholecystectomy", "history of hip replacement",
]

BLACKLIST_CONTAINS = [
    "appendectomy", "cholecystectomy", "hip replacement", "endoprosthetic",
    "resection of", "stenting of", "shunt placement", "shunt explantation",
    "left eye retinal", "chorioretinopathy",
    "pressure sore", "pressure ulcer",
]


def is_blocked(name):
    n = name.lower().strip()

    # Exact match
    if n in BLACKLIST_EXACT:
        return True

    # Starts with
    for prefix in BLACKLIST_STARTSWITH:
        if n.startswith(prefix):
            return True

    # Contains (but only for short names to avoid blocking legitimate conditions)
    for term in BLACKLIST_CONTAINS:
        if term in n and len(n) < len(term) + 40:
            return True

    return False


# ══════════════════════════════════════════════════════════════
#  NORMALIZATION + MATCHING FOR MERGE
# ══════════════════════════════════════════════════════════════

STOP_WORDS = {
    'of', 'the', 'a', 'an', 'in', 'on', 'at', 'to', 'and', 'or',
    'with', 'by', 'for', 'from', 'due', 'secondary', 'caused',
    'associated', 'related', 'type', 'sided', 'status', 'post',
}


def norm_name(name):
    n = name.lower().strip()
    n = re.sub(r'\(.*?\)', '', n).strip()
    for p in ["status post ", "history of ", "s/p ", "known ", "chronic "]:
        if n.startswith(p):
            n = n[len(p):]
    return " ".join(n.split())


def tokenize(name):
    n = norm_name(name)
    n = re.sub(r'[,;:\-/\(\)]', ' ', n)
    tokens = []
    for t in n.split():
        if t in STOP_WORDS or len(t) <= 1:
            continue
        # Simple stem
        if t.endswith('s') and len(t) > 4 and not t.endswith('ss') and not t.endswith('sis') and not t.endswith('us'):
            t = t[:-1]
        tokens.append(t)
    return tokens


def tokens_similar(t1, t2):
    if t1 == t2:
        return True
    # Prefix match for morphological variants
    min_len = min(len(t1), len(t2))
    if min_len >= 5 and t1[:5] == t2[:5]:
        return True
    if min_len >= 4 and t1[:4] == t2[:4] and max(len(t1), len(t2)) <= min_len + 3:
        return True
    # Synonyms
    syns = [
        {'cancer', 'carcinoma', 'malignancy', 'neoplasm', 'tumor', 'tumour'},
        {'disease', 'disorder'},
        {'hemorrhage', 'haemorrhage', 'bleeding'},
        {'hematoma', 'haematoma'},
        {'anemia', 'anaemia'},
        {'edema', 'oedema'},
        {'recurrent', 'recurrence', 'recurring'},
        {'mucinous', 'myxoid'},
    ]
    for s in syns:
        if t1 in s and t2 in s:
            return True
    return False


def token_overlap_score(name1, name2):
    t1 = tokenize(name1)
    t2 = tokenize(name2)
    if not t1 or not t2:
        return 0.0
    matched = 0
    used = set()
    for a in t1:
        for j, b in enumerate(t2):
            if j not in used and tokens_similar(a, b):
                matched += 1
                used.add(j)
                break
    denom = min(len(t1), len(t2))
    return matched / denom if denom else 0.0


def names_match(a, b):
    """Check if two condition names refer to same condition (for merging)."""
    na = norm_name(a)
    nb = norm_name(b)
    if na == nb:
        return True
    if len(na) > 5 and len(nb) > 5 and (na in nb or nb in na):
        return True
    score = token_overlap_score(a, b)
    if score >= 0.6:
        return True
    return False


def merge(conds):
    merged = {}
    for c in conds:
        cat = c.get("category", "")
        sub = c.get("subcategory", "")
        name = c.get("condition_name", "")

        found = None
        for k, v in merged.items():
            # Same or similar category
            same_cat = (k[0] == cat and k[1] == sub)
            close_cat = (k[0] == cat)  # same top-level category

            if names_match(name, v["condition_name"]):
                if same_cat or close_cat or token_overlap_score(name, v["condition_name"]) >= 0.7:
                    found = k
                    break

        if found:
            ex = merged[found]
            # Merge evidence
            seen = set()
            for e in ex.get("evidence", []):
                seen.add((e.get("note_id"), e.get("line_no")))
            for ev in c.get("evidence", []):
                if (ev.get("note_id"), ev.get("line_no")) not in seen:
                    ex["evidence"].append(ev)

            # Keep more descriptive name (longer, unless extremely long)
            if len(name) > len(ex["condition_name"]) and len(name) < 100:
                ex["condition_name"] = name

            # Update status from most recent note
            new_max = max((e.get("note_id", "") for e in c.get("evidence", [])), default="")
            old_max = max((e.get("note_id", "") for e in ex.get("evidence", [])), default="")
            if new_max >= old_max:
                ex["status"] = c.get("status", ex["status"])
            if c.get("onset") and not ex.get("onset"):
                ex["onset"] = c["onset"]
        else:
            merged[(cat, sub, norm_name(name))] = c.copy()

    return list(merged.values())


# ══════════════════════════════════════════════════════════════
#  VALIDATE + DATE FIX + LINE FIX
# ══════════════════════════════════════════════════════════════

def validate(result, pid, valid_cats, valid_statuses):
    if not result:
        return {"patient_id": pid, "conditions": []}
    result["patient_id"] = pid
    cleaned = []
    for c in result.get("conditions", []):
        c = fix_cat(c, valid_cats)
        cat, sub = c.get("category", ""), c.get("subcategory", "")
        if cat not in valid_cats or sub not in valid_cats.get(cat, []):
            logger.debug(f"  Dropped (bad category): {c.get('condition_name')} → {cat}.{sub}")
            continue
        if is_blocked(c.get("condition_name", "")):
            logger.debug(f"  Dropped (blocked): {c.get('condition_name')}")
            continue
        if c.get("status") not in valid_statuses:
            c["status"] = "active"
        ev = [e for e in c.get("evidence", [])
              if isinstance(e, dict) and "note_id" in e and "span" in e]
        for e in ev:
            try:
                e["line_no"] = int(e.get("line_no", 1))
            except:
                e["line_no"] = 1
        c["evidence"] = ev
        if ev:
            cleaned.append(c)
    result["conditions"] = cleaned
    return result


MN = {
    "01": "January", "02": "February", "03": "March", "04": "April",
    "05": "May", "06": "June", "07": "July", "08": "August",
    "09": "September", "10": "October", "11": "November", "12": "December",
    "1": "January", "2": "February", "3": "March", "4": "April",
    "5": "May", "6": "June", "7": "July", "8": "August",
    "9": "September",
}

MONTH_NAMES = {
    "january": "January", "february": "February", "march": "March",
    "april": "April", "may": "May", "june": "June", "july": "July",
    "august": "August", "september": "September", "october": "October",
    "november": "November", "december": "December",
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "jun": "June", "jul": "July", "aug": "August", "sep": "September",
    "oct": "October", "nov": "November", "dec": "December",
}


def fix_date(o):
    if not o or str(o).strip().lower() in ("null", "none", "unknown", "n/a", ""):
        return None
    o = str(o).strip()

    # Already good format: "March 2014", "16 March 2026", "2014"
    if re.match(r"^[A-Z][a-z]+ \d{4}$", o):
        return o
    if re.match(r"^\d{1,2} [A-Z][a-z]+ \d{4}$", o):
        return o
    if re.match(r"^\d{4}$", o):
        return o

    # MM/YYYY
    m = re.match(r"^(\d{1,2})/(\d{4})$", o)
    if m and MN.get(m.group(1)):
        return f"{MN[m.group(1)]} {m.group(2)}"

    # YYYY-MM or YYYY-MM-DD
    m = re.match(r"^(\d{4})-(\d{1,2})(?:-\d{1,2})?$", o)
    if m and MN.get(m.group(2)):
        return f"{MN[m.group(2)]} {m.group(1)}"

    # DD.MM.YYYY
    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$", o)
    if m and MN.get(m.group(2)):
        return f"{int(m.group(1))} {MN[m.group(2)]} {m.group(3)}"

    # MM.YYYY
    m = re.match(r"^(\d{1,2})\.(\d{4})$", o)
    if m and MN.get(m.group(1)):
        return f"{MN[m.group(1)]} {m.group(2)}"

    # DD/MM/YYYY
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", o)
    if m and MN.get(m.group(2)):
        return f"{int(m.group(1))} {MN[m.group(2)]} {m.group(3)}"

    # "month yyyy" with lowercase
    m = re.match(r"^([a-z]+)\s+(\d{4})$", o.lower())
    if m and m.group(1) in MONTH_NAMES:
        return f"{MONTH_NAMES[m.group(1)]} {m.group(2)}"

    # "dd month yyyy" with lowercase
    m = re.match(r"^(\d{1,2})\s+([a-z]+)\s+(\d{4})$", o.lower())
    if m and m.group(2) in MONTH_NAMES:
        return f"{int(m.group(1))} {MONTH_NAMES[m.group(2)]} {m.group(3)}"

    return o


def extract_note_date(note):
    """Extract the encounter/document date from note header."""
    for line in note["lines"][:20]:
        # DD.MM.YYYY patterns
        m = re.search(r'(\d{1,2})\.(\d{1,2})\.(\d{4})', line)
        if m:
            day, month, year = m.group(1), m.group(2), m.group(3)
            if MN.get(month) and 1900 < int(year) < 2100:
                return f"{int(day)} {MN[month]} {year}"

        # YYYY-MM-DD
        m = re.search(r'(\d{4})-(\d{1,2})-(\d{1,2})', line)
        if m:
            year, month, day = m.group(1), m.group(2), m.group(3)
            if MN.get(month) and 1900 < int(year) < 2100:
                return f"{int(day)} {MN[month]} {year}"

        # Month YYYY in header
        m = re.search(r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})', line, re.I)
        if m:
            return f"{m.group(1).capitalize()} {m.group(2)}"

    return None


def date_from_ev(c):
    """Extract date from evidence spans."""
    for ev in c.get("evidence", []):
        s = ev.get("span", "")

        # DD.MM.YYYY
        m = re.search(r'(\d{1,2})\.(\d{1,2})\.(\d{4})', s)
        if m and MN.get(m.group(2)):
            return f"{int(m.group(1))} {MN[m.group(2)]} {m.group(3)}"

        # MM/YYYY
        m = re.search(r'(\d{1,2})/(\d{4})', s)
        if m and MN.get(m.group(1)):
            return f"{MN[m.group(1)]} {m.group(2)}"

        # MM.YYYY
        m = re.search(r'(\d{1,2})\.(\d{4})', s)
        if m and MN.get(m.group(1)):
            return f"{MN[m.group(1)]} {m.group(2)}"

        # "since YYYY" or "in YYYY"
        m = re.search(r'(?:since|in|from|diagnosed)\s+(\d{4})', s, re.I)
        if m:
            return m.group(1)

        # "Month YYYY"
        m = re.search(
            r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})',
            s, re.I)
        if m:
            return f"{m.group(1).capitalize()} {m.group(2)}"

        # "first diagnosis: MM/YYYY"
        m = re.search(r'(?:first\s+diagnosis|ED|diagnosis)[:\s]+(\d{1,2})[./](\d{4})', s, re.I)
        if m and MN.get(m.group(1)):
            return f"{MN[m.group(1)]} {m.group(2)}"

    return None


def fix_dates_v2(result, notes):
    """Comprehensive date fixing."""
    # Pre-compute note dates
    note_dates = {}
    for note in notes:
        nd = extract_note_date(note)
        if nd:
            note_dates[note["note_id"]] = nd

    for c in result.get("conditions", []):
        # Fix format of existing onset
        c["onset"] = fix_date(c.get("onset"))

        # Try evidence spans
        if not c.get("onset"):
            d = date_from_ev(c)
            if d:
                c["onset"] = fix_date(d)

        # Try to get date from earliest evidence note
        if not c.get("onset"):
            ev_notes = sorted(set(ev.get("note_id", "") for ev in c.get("evidence", [])))
            for nid in ev_notes:
                if nid in note_dates:
                    c["onset"] = fix_date(note_dates[nid])
                    break

        # Search surrounding lines in notes for date context
        if not c.get("onset"):
            for ev in c.get("evidence", []):
                nid = ev.get("note_id", "")
                line_no = ev.get("line_no", 1)
                for note in notes:
                    if note["note_id"] == nid:
                        for offset in range(-5, 6):
                            idx = line_no - 1 + offset
                            if 0 <= idx < len(note["lines"]):
                                line = note["lines"][idx]
                                # "since MM/YYYY" or "known since MM.YYYY"
                                m = re.search(
                                    r'(?:since|diagnosed|known since|onset|began|started|first\s+diagnosis)[:\s]+(?:in\s+)?(\d{1,2})[./](\d{4})',
                                    line, re.I)
                                if m and MN.get(m.group(1)):
                                    c["onset"] = f"{MN[m.group(1)]} {m.group(2)}"
                                    break
                                m = re.search(r'(?:since|diagnosed|onset)\s+(?:in\s+)?(\d{4})\b', line, re.I)
                                if m:
                                    c["onset"] = m.group(1)
                                    break
                                m = re.search(
                                    r'(?:since|diagnosed)\s+(?:in\s+)?(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})',
                                    line, re.I)
                                if m:
                                    c["onset"] = f"{m.group(1).capitalize()} {m.group(2)}"
                                    break
                        if c.get("onset"):
                            break
                if c.get("onset"):
                    break

    return result


def fix_lines(result, notes):
    """Fix line numbers to match actual content."""
    lookup = {n["note_id"]: n["lines"] for n in notes}
    for c in result.get("conditions", []):
        for ev in c.get("evidence", []):
            nid = ev.get("note_id", "")
            if nid not in lookup:
                continue
            lines = lookup[nid]
            span = (ev.get("span") or "").strip()
            if not span:
                continue
            cl = ev.get("line_no", 1)
            if 1 <= cl <= len(lines) and span in lines[cl - 1]:
                continue
            for i, ln in enumerate(lines, 1):
                if span in ln:
                    ev["line_no"] = i
                    break


# ══════════════════════════════════════════════════════════════
#  CHUNKING for large note sets
# ══════════════════════════════════════════════════════════════

def chunk_notes(notes, max_chars=12000):
    """Group notes into chunks that fit within token limits."""
    chunks = []
    current_chunk = []
    current_size = 0

    for note in notes:
        note_text = format_note(note)
        note_size = len(note_text)

        if current_size + note_size > max_chars and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_size = 0

        current_chunk.append(note)
        current_size += note_size

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ══════════════════════════════════════════════════════════════
#  MAIN PROCESSING
# ══════════════════════════════════════════════════════════════

def process_patient(client, model, data_dir, pid, sys_prompt,
                    refine_prompt, valid_cats, valid_statuses, temp,
                    tracker, delay):
    logger.info(f"▸ {pid}")
    notes = load_notes(data_dir, pid)
    if not notes:
        return {"patient_id": pid, "conditions": []}
    logger.info(f"  {len(notes)} notes")

    all_raw = []
    chunks = chunk_notes(notes)
    logger.info(f"  {len(chunks)} chunk(s)")

    for ci, chunk in enumerate(chunks):
        logger.info(f"  Chunk [{ci + 1}/{len(chunks)}]: {[n['note_id'] for n in chunk]}")
        time.sleep(delay)

        notes_text = "\n\n".join(format_note(n) for n in chunk)
        user_msg = f"Extract ALL conditions for patient {pid}.\n\n{notes_text}\n\nReturn JSON only."
        r = call_llm(client, model, sys_prompt, user_msg, temp, tracker)

        if r and not r.get("_413"):
            conds = r.get("conditions", [])
            if not conds and isinstance(r, dict):
                # Maybe nested differently
                for v in r.values():
                    if isinstance(v, list) and v and isinstance(v[0], dict) and "condition_name" in v[0]:
                        conds = v
                        break
            all_raw.extend(conds)
            logger.info(f"    {len(conds)} conditions extracted")
        elif r and r.get("_413"):
            # If chunk too large, process notes individually
            logger.info(f"    Chunk too large, processing notes individually")
            for note in chunk:
                time.sleep(delay)
                note_text = format_note(note)
                user_msg = f"Extract ALL conditions for patient {pid}.\n\n{note_text}\n\nReturn JSON only."
                r2 = call_llm(client, model, sys_prompt, user_msg, temp, tracker)
                if r2 and not r2.get("_413") and "conditions" in r2:
                    all_raw.extend(r2["conditions"])
                    logger.info(f"      {note['note_id']}: {len(r2['conditions'])} conditions")

    if not all_raw:
        return {"patient_id": pid, "conditions": []}

    # Fix categories
    for c in all_raw:
        fix_cat(c, valid_cats)

    # Merge duplicates
    merged = merge(all_raw)
    logger.info(f"  After merge: {len(merged)} conditions")

    # Refine with LLM
    time.sleep(delay)
    logger.info(f"  Refining...")
    summary = json.dumps({"patient_id": pid, "conditions": merged}, indent=1, ensure_ascii=False)

    # Truncate if too long
    if len(summary) > 15000:
        summary = summary[:15000] + "\n...(truncated)"

    r = call_llm(client, model, refine_prompt, f"Refine conditions for {pid}:\n{summary}\nReturn JSON only.", temp,
                 tracker)
    if r and "conditions" in r:
        refined = r["conditions"]
        # Only use refined if it didn't lose too many conditions
        if len(refined) >= len(merged) * 0.5:
            merged = refined
            logger.info(f"  Refined: {len(merged)} conditions")
        else:
            logger.warning(f"  Refinement lost too many conditions ({len(refined)} vs {len(merged)}), keeping original")

    # Final fix categories and merge
    for c in merged:
        fix_cat(c, valid_cats)
    merged = merge(merged)

    # Validate
    result = validate({"patient_id": pid, "conditions": merged}, pid, valid_cats, valid_statuses)

    # Fix line numbers
    fix_lines(result, notes)

    # Fix dates
    fix_dates_v2(result, notes)

    logger.info(f"  ✓ {len(result['conditions'])} final conditions")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--patient-list", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--taxonomy", default="taxonomy.json")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--delay", type=float, default=35.0)
    parser.add_argument("--patient-delay", type=float, default=60.0)
    parser.add_argument("--labels-dir", default=None)
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL")
    base_url = os.environ.get("OPENAI_BASE_URL")
    if not api_key:
        sys.exit("Set OPENAI_API_KEY")
    if not model:
        sys.exit("Set OPENAI_MODEL")

    valid_cats, valid_statuses, tax = load_taxonomy(args.taxonomy)

    # Load few-shot examples
    few_shot = load_few_shot(args.labels_dir)
    sys_prompt = EXTRACT_PROMPT
    if few_shot:
        sys_prompt = EXTRACT_PROMPT + "\n" + few_shot

    client_kw = {"api_key": api_key}
    if base_url:
        client_kw["base_url"] = base_url
    client = OpenAI(**client_kw)

    with open(args.patient_list) as f:
        pids = json.load(f)

    logger.info(f"Processing {len(pids)} patients | delay={args.delay}s | model={model}")
    os.makedirs(args.output_dir, exist_ok=True)
    tracker = TokenTracker()
    start = time.time()

    for i, pid in enumerate(pids):
        result = process_patient(
            client, model, args.data_dir, pid,
            sys_prompt, REFINE_PROMPT, valid_cats,
            valid_statuses, args.temperature,
            tracker, args.delay
        )
        out = os.path.join(args.output_dir, f"{pid}.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        if i < len(pids) - 1:
            time.sleep(args.patient_delay)

    elapsed = (time.time() - start) / 60
    logger.info(
        f"Done — {len(pids)} patients in {elapsed:.1f}min | "
        f"{tracker.calls} calls | {tracker.tokens} tokens"
    )


if __name__ == "__main__":
    main()