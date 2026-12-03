"""
Sprint 5: Dataset Preparation & Audit (Dataset A + Dataset B)
===========================================================
Maintains strict separation between:
  - Dataset A (Public Medical Dataset): Data/Public/Symptom2Disease.csv
      -> Data/Public/symptom2disease_clean.csv
  - Dataset B (Hadoti & Marwari Corpus): Data/Processed/processed_symptoms.csv
      -> Data/Processed/enhanced_symptoms.csv
      -> Data/Processed/disease_annotation_template.csv
      -> Data/Processed/annotation_guidelines.md

Strictly preserves original Sprint 1-4 files and NEVER invents disease labels.
"""

import os
import re
import sys

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
PROCESSED_DIR = os.path.join(REPO_DIR, "Data", "Processed")
PUBLIC_DIR = os.path.join(REPO_DIR, "Data", "Public")

# Dataset A paths
PUBLIC_RAW_CSV = os.path.join(PUBLIC_DIR, "Symptom2Disease.csv")
PUBLIC_CLEAN_CSV = os.path.join(PUBLIC_DIR, "symptom2disease_clean.csv")

# Dataset B paths
INPUT_CSV = os.path.join(PROCESSED_DIR, "processed_symptoms.csv")
ENHANCED_CSV = os.path.join(PROCESSED_DIR, "enhanced_symptoms.csv")
ANNOTATION_CSV = os.path.join(PROCESSED_DIR, "disease_annotation_template.csv")
ANNOTATION_GUIDE_MD = os.path.join(PROCESSED_DIR, "annotation_guidelines.md")

from symptom_enhancer import EnhancedRegionalSymptomExtractor


def prepare_public_dataset(raw_csv: str = PUBLIC_RAW_CSV, clean_csv: str = PUBLIC_CLEAN_CSV):
    """Clean, deduplicate, and standardize Dataset A (Symptom2Disease)."""
    if not os.path.exists(raw_csv):
        raise FileNotFoundError(f"Public dataset not found: {raw_csv}")

    df = pd.read_csv(raw_csv)
    raw_count = len(df)
    missing_before = int(df[["label", "text"]].isna().sum().sum())

    # Drop index artifact column if present
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]].copy()
    df["text"] = df["text"].astype(str).apply(lambda s: re.sub(r"\s+", " ", s).strip())
    df["disease"] = df["label"].astype(str).str.strip().str.title()

    df = df[(df["text"] != "") & (df["disease"] != "")].copy()
    dup_count = int(df["text"].duplicated().sum())
    df_clean = df.drop_duplicates(subset=["text"], keep="first")[["text", "disease"]].reset_index(drop=True)

    os.makedirs(os.path.dirname(clean_csv), exist_ok=True)
    df_clean.to_csv(clean_csv, index=False, encoding="utf-8")

    class_counts = df_clean["disease"].value_counts()

    print("=" * 65)
    print("DATASET A (PUBLIC): SYMPTOM2DISEASE PREPROCESSING")
    print("=" * 65)
    print(f"Input file                 : {raw_csv}")
    print(f"Raw records                : {raw_count}")
    print(f"Missing values             : {missing_before}")
    print(f"Duplicate texts removed    : {dup_count}")
    print(f"Clean unique records       : {len(df_clean)}")
    print(f"Disease classes            : {len(class_counts)}")
    print(f"Samples per class (min/max): {int(class_counts.min())} / {int(class_counts.max())}")
    print(f"Saved clean dataset        : {clean_csv}")

    return {
        "raw_count": raw_count,
        "dup_count": dup_count,
        "clean_count": len(df_clean),
        "n_classes": len(class_counts),
        "min_class_count": int(class_counts.min()),
        "max_class_count": int(class_counts.max()),
    }


def prepare_regional_dataset(input_csv: str = INPUT_CSV):
    """Deduplicate Dataset B (Hadoti/Marwari), run enhanced NLP extraction, and create annotation template."""
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Sprint 4 processed file not found: {input_csv}")

    df = pd.read_csv(input_csv)
    total_before = len(df)
    baseline_non_empty = int(df["extracted_symptoms"].notna().sum())

    dup_count = int(df["raw_transcript"].duplicated().sum())
    df_dedup = df.drop_duplicates(subset=["raw_transcript"], keep="first").copy()
    total_after_dedup = len(df_dedup)

    enhancer = EnhancedRegionalSymptomExtractor()
    enhanced_rows = []
    annotation_rows = []

    for _, row in df_dedup.iterrows():
        raw_text = str(row["raw_transcript"])
        rec = enhancer.process_transcript(
            text=raw_text,
            filename=str(row["filename"]),
            gender=str(row["gender"]),
        )

        symptoms_str = "; ".join(rec["extracted_symptoms"])
        parts_str = "; ".join(rec["affected_body_parts"])
        baseline_sym = "" if pd.isna(row["extracted_symptoms"]) else str(row["extracted_symptoms"])

        if rec["utterance_category"] == "non_medical_exclude_candidate":
            label_status = "non_medical_exclude"
        else:
            label_status = "unlabeled"

        enhanced_rows.append(
            {
                "filename": rec["filename"],
                "gender": rec["gender"],
                "source_dataset": row["source_dataset"],
                "detected_dialect": rec["detected_dialect"],
                "utterance_category": rec["utterance_category"],
                "baseline_symptoms": baseline_sym,
                "symptoms_count": rec["symptoms_count"],
                "extracted_symptoms": symptoms_str,
                "affected_body_parts": parts_str,
                "severity_level": rec["severity_level"],
                "duration": rec["duration"],
                "clinical_summary": rec["clinical_summary"],
                "normalized_transcript": rec["normalized_transcript"],
                "raw_transcript": rec["raw_transcript"],
                "label_status": label_status,
                "verified_disease_label": "",
            }
        )

        annotation_rows.append(
            {
                "filename": rec["filename"],
                "source_dataset": row["source_dataset"],
                "gender": row["gender"],
                "utterance_category": rec["utterance_category"],
                "extracted_symptoms": symptoms_str,
                "affected_body_parts": parts_str,
                "severity_level": rec["severity_level"],
                "duration": rec["duration"],
                "raw_transcript": rec["raw_transcript"],
                "label_status": label_status,
                "verified_disease_label": "",
                "verified_by": "",
                "verification_notes": "",
            }
        )

    df_enhanced = pd.DataFrame(enhanced_rows)
    df_annotation = pd.DataFrame(annotation_rows)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df_enhanced.to_csv(ENHANCED_CSV, index=False, encoding="utf-8-sig")
    df_annotation.to_csv(ANNOTATION_CSV, index=False, encoding="utf-8-sig")

    enhanced_non_empty = int((df_enhanced["symptoms_count"] > 0).sum())
    category_counts = df_enhanced["utterance_category"].value_counts().to_dict()
    status_counts = df_enhanced["label_status"].value_counts().to_dict()

    guide_text = f"""# Medical Disease Annotation Guidelines (Dataset B: Hadoti & Marwari)

## Purpose
The regional dataset (`Data/Transcripts/` and `Data/Processed/processed_symptoms.csv`) contains **180 audio transcripts** in Hadoti and Marwari, but **does not include medically verified disease labels**.
Dataset B is kept strictly separate from Dataset A (`Data/Public/Symptom2Disease.csv`). All regional disease annotations must be verified by a qualified medical expert before supervised regional training/validation.

## Dataset B Audit Summary
* **Raw Records (`processed_symptoms.csv`):** {total_before}
* **Duplicate `raw_transcript` Rows Removed:** {dup_count}
* **Unique Records Remaining:** {total_after_dedup}
* **Records with Extracted Symptoms (Sprint 4 Baseline):** {baseline_non_empty} / {total_before}
* **Records with Extracted Symptoms (Sprint 5 Enhanced Extractor):** {enhanced_non_empty} / {total_after_dedup}
* **Verified Disease Labels Currently Available:** 0

## Utterance Categories
{chr(10).join(f"- `{k}`: {v}" for k, v in category_counts.items())}

## Label Status Definitions (`label_status` in `disease_annotation_template.csv`)
1. `verified` — Reviewed and assigned a confirmed `verified_disease_label` by a qualified medical expert.
2. `unverified` — Draft label awaiting medical review (excluded from verified training).
3. `unlabeled` — Not yet reviewed (excluded from training).
4. `non_medical_exclude` — Non-medical chatter or greeting/filler (excluded from training).

## How to Train on Verified Regional Labels Later
Once `verified_disease_label` and `label_status = verified` are populated in `Data/Processed/disease_annotation_template.csv`, run:
```bash
python Source/disease_prediction/train_model.py --dataset-mode regional
```
"""
    with open(ANNOTATION_GUIDE_MD, "w", encoding="utf-8") as f:
        f.write(guide_text)

    print("\n" + "=" * 65)
    print("DATASET B (REGIONAL): HADOTI & MARWARI AUDIT & PREPARATION")
    print("=" * 65)
    print(f"Input dataset                  : {input_csv}")
    print(f"Total records before dedup     : {total_before}")
    print(f"Duplicate transcripts removed  : {dup_count}")
    print(f"Unique records after dedup     : {total_after_dedup}")
    print(f"Baseline extracted symptoms    : {baseline_non_empty} / {total_before}")
    print(f"Enhanced extracted symptoms    : {enhanced_non_empty} / {total_after_dedup}")
    print("Utterance categories:")
    for k, v in category_counts.items():
        print(f"  - {k:<32}: {v}")
    print("Label status breakdown:")
    for k, v in status_counts.items():
        print(f"  - {k:<32}: {v}")
    print(f"Saved files: {ENHANCED_CSV}, {ANNOTATION_CSV}, {ANNOTATION_GUIDE_MD}")

    return {
        "total_before": total_before,
        "dup_count": dup_count,
        "total_after_dedup": total_after_dedup,
        "baseline_non_empty": baseline_non_empty,
        "enhanced_non_empty": enhanced_non_empty,
        "category_counts": category_counts,
        "status_counts": status_counts,
    }


def prepare_datasets(input_csv: str = INPUT_CSV):
    """Prepare both Dataset A (if available) and Dataset B while keeping them separate."""
    results = {}
    if os.path.exists(PUBLIC_RAW_CSV):
        results["dataset_a"] = prepare_public_dataset()
    results["dataset_b"] = prepare_regional_dataset(input_csv=input_csv)
    return results


if __name__ == "__main__":
    prepare_datasets()
