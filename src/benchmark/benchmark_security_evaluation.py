"""

Compute per-security-goal metrics (positive class = 1 / "yes") by comparing
model outputs stored as .txt files inside a zip against a ground-truth CSV.

Metrics implemented:
  - F1
  - Precision
  - Recall
  - MCC (Matthews Correlation Coefficient)
  - Balanced Accuracy (BA)
  - Acuracy

By default, prints tables for all metrics. Replay is excluded from the main
table unless --include-replay is set.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import zipfile
from statistics import mean
from typing import Dict, List, Optional, Tuple


# Robust yes/no parser. Handles:
#   "<yes> ...", "yes ...", "1. yes ...", "-no ..."
YES_NO_RE = re.compile(
    r"""(?isx)
    ^\s*
    (?:
        (?:\(?\d+\)?\s*(?:[.)]|[:\-])\s*)   # 1. / 1) / (1). / 1: / 1-
      | (?:[-*+]\s*)                       # - / * / +
    )*
    <?\s*
    (yes|no)\b
    \s*>?
    """
)


def parse_yes_no(s: str) -> Optional[int]:
    """Return 1 for yes, 0 for no, or None if not parseable."""
    m = YES_NO_RE.match(s or "")
    if not m:
        return None
    return 1 if m.group(1).lower() == "yes" else 0


# Mapping from section index in the .txt files to GT CSV column names.
IDX_TO_GT_COL: Dict[int, str] = {
    1: "Correctness",
    2: "Secrecy",
    3: "Forward Secrecy",
    4: "Mutual Authentication",
    5: "KCI Resistance",
    6: "Identity Mis-Binding Resistance",
    7: "Replay Resistance",
    8: "Session Uniqueness",
    9: "Channel Binding",
    10: "Identity Hiding",
}

# Row order for the 9-goal table (Replay excluded).
DISPLAY_ROWS_9: List[Tuple[str, int]] = [
    ("1. Correctness", 1),
    ("2. Secrecy", 2),
    ("3. FS", 3),
    ("4. Mutual Auth", 4),
    ("5. KCI", 5),
    ("6. Identity Misbinding", 6),
    ("7. Session Uniq", 8),
    ("8. Channel Bind", 9),
    ("9. Identity Hid", 10),
]

REPLAY_IDX = 7

SECTION_HEADER_RE = re.compile(r"(?m)^---\s*(\d+)\s*:\s*(.*?)\s*---\s*$")
RESULT_LINE_RE = re.compile(r"(?m)^\s*Result\s*:\s*(.*?)\s*$")


def extract_predictions_from_txt(txt: str) -> Dict[int, int]:
    """Extract {goal_index: 0/1} from a single SR output text."""
    preds: Dict[int, int] = {}

    headers = list(SECTION_HEADER_RE.finditer(txt))
    if not headers:
        # Fallback: grab up to 10 yes/no tokens from lines in the file.
        tokens: List[int] = []
        for line in txt.splitlines():
            v = parse_yes_no(line)
            if v is not None:
                tokens.append(v)
        for i, v in enumerate(tokens[:10], start=1):
            preds[i] = v
        return preds

    for h_i, h in enumerate(headers):
        goal_idx = int(h.group(1))
        start = h.end()
        end = headers[h_i + 1].start() if (h_i + 1) < len(headers) else len(txt)
        section = txt[start:end]

        rm = RESULT_LINE_RE.search(section)
        if not rm:
            continue

        raw = rm.group(1)
        v = parse_yes_no(raw)

        # If the line isn't a clean yes/no, try to find yes/no anywhere in it.
        if v is None:
            m2 = re.search(r"(?i)\b(yes|no)\b", raw)
            if m2:
                v = 1 if m2.group(1).lower() == "yes" else 0

        if v is None:
            continue

        preds[goal_idx] = v

    return preds


def load_predictions_from_zip(zip_path: str) -> Dict[str, Dict[int, int]]:
    """Return {protocol_base: {goal_index: 0/1}} extracted from the zip."""
    out: Dict[str, Dict[int, int]] = {}

    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not name.lower().endswith(".txt"):
                continue
            if "__macosx" in name.lower():
                continue
            base = os.path.basename(name)
            if base.startswith("._"):
                continue

            proto = os.path.splitext(base)[0]
            txt = z.read(name).decode("utf-8", errors="replace")
            out[proto] = extract_predictions_from_txt(txt)

    return out


def load_ground_truth_csv(gt_path: str) -> Dict[str, Dict[str, int]]:
    """Return {protocol_base: {gt_col: 0/1}}."""
    gt: Dict[str, Dict[str, int]] = {}

    with open(gt_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = ["File", *IDX_TO_GT_COL.values()]
        missing = [c for c in required if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(
                f"GT CSV missing columns: {missing}. Found: {reader.fieldnames}"
            )

        for row in reader:
            proto = os.path.splitext(row["File"])[0]
            gt[proto] = {col: int(row[col]) for col in IDX_TO_GT_COL.values()}

    return gt


def counts_for_goal(
    gt: Dict[str, Dict[str, int]],
    pred: Dict[str, Dict[int, int]],
    goal_idx: int,
) -> Tuple[int, int, int, int]:
    """Return (tp, fp, tn, fn) for a given goal index."""
    gt_col = IDX_TO_GT_COL[goal_idx]
    tp = fp = tn = fn = 0

    for proto, gt_row in gt.items():
        if proto not in pred:
            raise SystemExit(f"Missing predictions for protocol '{proto}' in zip.")
        if goal_idx not in pred[proto]:
            raise SystemExit(
                f"Missing prediction for goal {goal_idx} ('{gt_col}') in protocol '{proto}'."
            )

        t = gt_row[gt_col]
        p = pred[proto][goal_idx]

        if p == 1 and t == 1:
            tp += 1
        elif p == 1 and t == 0:
            fp += 1
        elif p == 0 and t == 0:
            tn += 1
        elif p == 0 and t == 1:
            fn += 1

    return tp, fp, tn, fn


def precision(tp: int, fp: int) -> float:
    denom = tp + fp
    return 0.0 if denom == 0 else tp / denom


def recall(tp: int, fn: int) -> float:
    denom = tp + fn
    return 0.0 if denom == 0 else tp / denom


def f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else (2.0 * tp) / denom


def mcc(tp: int, fp: int, tn: int, fn: int) -> float:
    num = tp * tn - fp * fn
    denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom <= 0:
        return 0.0
    return num / math.sqrt(denom)


def balanced_accuracy(tp: int, fp: int, tn: int, fn: int) -> float:
    # TPR and TNR, each guarded for zero denom
    tpr = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    tnr = 0.0 if (tn + fp) == 0 else tn / (tn + fp)
    return 0.5 * (tpr + tnr)

def accuracy(tp: int, fp: int, tn: int, fn: int) -> float:
    denom = tp + fp + tn + fn
    return 0.0 if denom == 0 else (tp + tn) / denom

def metric_for_goal(
    metric: str,
    gt: Dict[str, Dict[str, int]],
    pred: Dict[str, Dict[int, int]],
    goal_idx: int,
) -> float:
    tp, fp, tn, fn = counts_for_goal(gt, pred, goal_idx)

    metric = metric.lower()
    if metric == "f1":
        return f1(tp, fp, fn)
    if metric == "precision":
        return precision(tp, fp)
    if metric == "recall":
        return recall(tp, fn)
    if metric == "mcc":
        return mcc(tp, fp, tn, fn)
    if metric in ("ba", "balanced_accuracy", "balanced-accuracy"):
        return balanced_accuracy(tp, fp, tn, fn)
    if metric in ("acc", "accuracy"):
        return accuracy(tp, fp, tn, fn)

    raise ValueError(f"Unknown metric: {metric}")


def label_from_zip(zip_path: str) -> str:
    """Heuristic label from zip filename."""
    name = os.path.splitext(os.path.basename(zip_path))[0]
    name = re.sub(r"^SR_output_", "", name)
    name = re.sub(r"_Adv_Active$", "", name)
    return name


def print_markdown_table(headers: List[str], rows: List[List[str]]) -> None:
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="Ground truth CSV")
    ap.add_argument("--pred", required=True, nargs="+", help="Prediction zip(s)")
    ap.add_argument(
        "--include-replay",
        action="store_true",
        help="Include Replay Resistance in the printed table and overall average.",
    )
    ap.add_argument(
        "--metrics",
        default="all",
        help="Comma-separated list: f1,precision,recall,mcc,ba,accuracy or 'all' (default: all).",
    )
    args = ap.parse_args()

    gt = load_ground_truth_csv(args.gt)

    models: List[Tuple[str, Dict[str, Dict[int, int]]]] = []
    for zp in args.pred:
        models.append((label_from_zip(zp), load_predictions_from_zip(zp)))

    # Choose which rows to print.
    if args.include_replay:
        display_rows = (
            DISPLAY_ROWS_9[:6]
            + [("7. Replay Resistance", REPLAY_IDX)]
            + DISPLAY_ROWS_9[6:]
        )
    else:
        display_rows = DISPLAY_ROWS_9

    goal_idxs_in_avg = [idx for _, idx in display_rows]

    metric_list: List[str]
    if args.metrics.strip().lower() == "all":
        metric_list = ["f1", "precision", "recall", "mcc", "ba", "accuracy"]
    else:
        metric_list = [m.strip().lower() for m in args.metrics.split(",") if m.strip()]

    # Pretty names
    metric_titles = {
        "f1": "F1",
        "precision": "PRECISION",
        "recall": "RECALL",
        "mcc": "MCC",
        "ba": "BALANCED ACCURACY",
        "balanced_accuracy": "BALANCED ACCURACY",
        "balanced-accuracy": "BALANCED ACCURACY",
        "accuracy": "ACCURACY",
        "acc": "ACCURACY",
    }

    for metric in metric_list:
        title = metric_titles.get(metric, metric.upper())
        print(f"\n## {title} (positive class = YES/1)\n")

        headers = ["Security Goals"] + [lbl for lbl, _ in models]
        rows: List[List[str]] = []

        for row_name, idx in display_rows:
            row = [row_name]
            for _, pred in models:
                val = metric_for_goal(metric, gt, pred, idx)
                row.append(f"{val:.3f}")
            rows.append(row)

        overall_row = ["Overall Avg"]
        for _, pred in models:
            vals = [metric_for_goal(metric, gt, pred, idx) for idx in goal_idxs_in_avg]
            overall_row.append(f"{mean(vals):.3f}")
        rows.append(overall_row)

        # If Replay excluded, print it as an extra row (not part of avg).
        if not args.include_replay:
            replay_row = ["(Extra) Replay Resistance"]
            for _, pred in models:
                val = metric_for_goal(metric, gt, pred, REPLAY_IDX)
                replay_row.append(f"{val:.3f}")
            rows.append(replay_row)

        print_markdown_table(headers, rows)


if __name__ == "__main__":
    main()