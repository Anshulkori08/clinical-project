#!/usr/bin/env python3
"""
evaluate.py — Fuzzy matching evaluator (improved)
"""

import json, os, sys, argparse, re
from collections import defaultdict


STOP_WORDS = {'of', 'the', 'a', 'an', 'in', 'on', 'at', 'to', 'and', 'or',
              'with', 'by', 'for', 'from', 'due', 'secondary', 'caused',
              'associated', 'related', 'sided', 'type', 'stage', 'status', 'post'}


def norm(name):
    n = name.lower().strip()
    n = re.sub(r'\(.*?\)', '', n).strip()
    for remove in [" with ", " due to ", " secondary to ",
                   " from ", " caused by ", " associated with "]:
        if remove in n:
            n = n.split(remove)[0].strip()
    return " ".join(n.split())


def tokenize(name):
    n = norm(name)
    n = re.sub(r'[,;:\-/\(\)]', ' ', n)
    tokens = []
    for t in n.split():
        if t in STOP_WORDS or len(t) <= 1:
            continue
        if t.endswith('s') and len(t) > 4 and not t.endswith('ss') and not t.endswith('sis') and not t.endswith('us'):
            t = t[:-1]
        tokens.append(t)
    return tokens


def tokens_similar(t1, t2):
    if t1 == t2:
        return True
    min_len = min(len(t1), len(t2))
    if min_len >= 5 and t1[:5] == t2[:5]:
        return True
    if min_len >= 4 and t1[:4] == t2[:4] and max(len(t1), len(t2)) <= min_len + 3:
        return True
    syns = [
        {'cancer', 'carcinoma', 'malignancy', 'neoplasm', 'tumor', 'tumour'},
        {'disease', 'disorder', 'syndrome'},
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


def token_overlap(tokens1, tokens2):
    if not tokens1 or not tokens2:
        return 0.0
    matched = 0
    used = set()
    for a in tokens1:
        for j, b in enumerate(tokens2):
            if j not in used and tokens_similar(a, b):
                matched += 1
                used.add(j)
                break
    denom = min(len(tokens1), len(tokens2))
    return matched / denom if denom else 0.0


def names_fuzzy_match(n1, n2):
    a = norm(n1)
    b = norm(n2)

    if a == b:
        return True
    if len(a) > 5 and len(b) > 5:
        if a in b or b in a:
            return True

    t1 = tokenize(n1)
    t2 = tokenize(n2)
    if token_overlap(t1, t2) >= 0.55:
        return True

    abbrevs = {
        "osas": "obstructive sleep apnea syndrome",
        "ards": "acute respiratory distress syndrome",
        "cad": "coronary artery disease",
        "dvt": "deep vein thrombosis",
        "niddm": "non-insulin-dependent diabetes mellitus",
        "copd": "chronic obstructive pulmonary disease",
        "tbi": "traumatic brain injury",
        "pad": "peripheral artery disease",
        "scc": "squamous cell carcinoma",
        "pfo": "persistent foramen ovale",
        "chf": "congestive heart failure",
    }
    for abbr, full in abbrevs.items():
        if (abbr in a and full in b) or (full in a and abbr in b):
            return True
        if (a == abbr and b.startswith(full)) or (b == abbr and a.startswith(full)):
            return True

    return False


def make_key(c):
    return (c.get("category", ""), c.get("subcategory", ""))


def evaluate_patient(pred_path, gold_path):
    with open(pred_path) as f:
        pred = json.load(f)
    with open(gold_path) as f:
        gold = json.load(f)

    pred_conds = pred.get("conditions", [])
    gold_conds = gold.get("conditions", [])

    matched_pred = set()
    matched_gold = set()
    status_ok = 0
    date_ok = 0

    # Pass 1: match by category+subcategory AND similar name
    for gi, gc in enumerate(gold_conds):
        g_cat_sub = make_key(gc)
        g_name = gc.get("condition_name", "")
        for pi, pc in enumerate(pred_conds):
            if pi in matched_pred:
                continue
            p_cat_sub = make_key(pc)
            p_name = pc.get("condition_name", "")
            if g_cat_sub == p_cat_sub and names_fuzzy_match(g_name, p_name):
                matched_gold.add(gi)
                matched_pred.add(pi)
                if pc.get("status") == gc.get("status"):
                    status_ok += 1
                p_onset = str(pc.get("onset", "")).strip().lower() if pc.get("onset") else None
                g_onset = str(gc.get("onset", "")).strip().lower() if gc.get("onset") else None
                if p_onset == g_onset:
                    date_ok += 1
                break

    # Pass 2: match by fuzzy name only (ignore category)
    for gi, gc in enumerate(gold_conds):
        if gi in matched_gold:
            continue
        g_name = gc.get("condition_name", "")
        for pi, pc in enumerate(pred_conds):
            if pi in matched_pred:
                continue
            p_name = pc.get("condition_name", "")
            if names_fuzzy_match(g_name, p_name):
                matched_gold.add(gi)
                matched_pred.add(pi)
                if pc.get("status") == gc.get("status"):
                    status_ok += 1
                p_onset = str(pc.get("onset", "")).strip().lower() if pc.get("onset") else None
                g_onset = str(gc.get("onset", "")).strip().lower() if gc.get("onset") else None
                if p_onset == g_onset:
                    date_ok += 1
                break

    tp = len(matched_gold)
    fp = len(pred_conds) - len(matched_pred)
    fn = len(gold_conds) - len(matched_gold)

    fn_names = [gold_conds[i].get("condition_name", "?")
                for i in range(len(gold_conds)) if i not in matched_gold]
    fp_names = [pred_conds[i].get("condition_name", "?")
                for i in range(len(pred_conds)) if i not in matched_pred]

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "status_ok": status_ok, "date_ok": date_ok,
        "fn_names": fn_names, "fp_names": fp_names,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--detailed", action="store_true")
    args = ap.parse_args()

    preds = {f[:-5]: os.path.join(args.preds, f)
             for f in os.listdir(args.preds) if f.endswith(".json")}
    golds = {f[:-5]: os.path.join(args.labels, f)
             for f in os.listdir(args.labels) if f.endswith(".json")}

    common = sorted(set(preds) & set(golds))
    if not common:
        sys.exit("No matching files.")

    totals = defaultdict(int)
    print(f"\n{'Patient':<15} {'Prec':>6} {'Rec':>6} {'F1':>6} "
          f"{'StAcc':>6} {'DtAcc':>6} {'TP':>4} {'FP':>4} {'FN':>4}")
    print("-" * 70)

    for pid in common:
        s = evaluate_patient(preds[pid], golds[pid])
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * p * r / (p + r) if p + r else 0
        sa = s["status_ok"] / tp if tp else 0
        da = s["date_ok"] / tp if tp else 0

        print(f"{pid:<15} {p:>6.2f} {r:>6.2f} {f1:>6.2f} "
              f"{sa:>6.2f} {da:>6.2f} {tp:>4} {fp:>4} {fn:>4}")

        if args.detailed:
            if s["fn_names"]:
                print(f"  MISSED: {s['fn_names']}")
            if s["fp_names"]:
                print(f"  EXTRA:  {s['fp_names']}")

        for k in ("tp", "fp", "fn", "status_ok", "date_ok"):
            totals[k] += s[k]

    print("-" * 70)
    tp_t = totals["tp"]
    P = tp_t / (tp_t + totals["fp"]) if tp_t + totals["fp"] else 0
    R = tp_t / (tp_t + totals["fn"]) if tp_t + totals["fn"] else 0
    F = 2 * P * R / (P + R) if P + R else 0
    SA = totals["status_ok"] / tp_t if tp_t else 0
    DA = totals["date_ok"] / tp_t if tp_t else 0
    print(f"{'OVERALL':<15} {P:>6.2f} {R:>6.2f} {F:>6.2f} "
          f"{SA:>6.2f} {DA:>6.2f} {tp_t:>4} {totals['fp']:>4} "
          f"{totals['fn']:>4}\n")


if __name__ == "__main__":
    main()