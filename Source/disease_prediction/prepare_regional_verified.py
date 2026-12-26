"""
Sprint 5+: Regional Verified Dataset Standardization & Clinical Verification
===========================================================================
Reads the team-annotated file `Data/Processed/disease_annotation_template_verified.csv`
without modifying it, standardizes the 50 originally labeled disease rows, and
audits/verifies the remaining medical conversation rows that explicitly state
clinical symptoms, lab tests, or doctor diagnoses grounded in the transcripts
and Marwari recording script.

Outputs:
  1. Data/Processed/regional_intent_dataset.csv       (All 172 unique rows: Medical vs Normal_Conversation)
  2. Data/Processed/regional_disease_verified_clean.csv (Verified & standardized regional disease dataset)
"""

import os
import sys

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
PROCESSED_DIR = os.path.join(REPO_DIR, "Data", "Processed")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from symptom_enhancer import EnhancedRegionalSymptomExtractor

VERIFIED_INPUT_CSV = os.path.join(PROCESSED_DIR, "disease_annotation_template_verified.csv")
INTENT_OUT_CSV = os.path.join(PROCESSED_DIR, "regional_intent_dataset.csv")
DISEASE_OUT_CSV = os.path.join(PROCESSED_DIR, "regional_disease_verified_clean.csv")


def _norm_key(val: str) -> str:
    return " ".join(str(val).strip().split())


CONVERSATION_ONLY_LABELS = {
    "Medical conversation",
    "Medical report conversation",
    "Medicin Coversation",
    "Normal Conversation",
    "Conversation",
    "Preshani aana",
}

# Canonical disease mapping for the 50 team-labeled rows
RAW_TO_CANONICAL_DISEASE = {
    # Viral Fever, Flu & Throat Infection
    "Fever": "Viral Fever, Flu & Throat Infection",
    "viral Flu": "Viral Fever, Flu & Throat Infection",
    "Fever & Cough": "Viral Fever, Flu & Throat Infection",
    "Fever & Headache": "Viral Fever, Flu & Throat Infection",
    "Cough & Fever & Cold": "Viral Fever, Flu & Throat Infection",
    "Cold & Weakness": "Viral Fever, Flu & Throat Infection",
    "Viral Flu & Common Cold &Allergy": "Viral Fever, Flu & Throat Infection",
    "Malaria and TB and viral": "Viral Fever, Flu & Throat Infection",
    "Bacterial,Viral infection": "Viral Fever, Flu & Throat Infection",
    "Allergy and tonsilaitis": "Viral Fever, Flu & Throat Infection",
    "Tonsillitis": "Viral Fever, Flu & Throat Infection",
    # Anemia & Nutritional Deficiency
    "vitamin & protine kami": "Anemia & Nutritional Deficiency",
    "Vitamin D kami": "Anemia & Nutritional Deficiency",
    "Vitamin kami": "Anemia & Nutritional Deficiency",
    "Vitamin B12 & iron kami": "Anemia & Nutritional Deficiency",
    "blood kami": "Anemia & Nutritional Deficiency",
    "Weakness": "Anemia & Nutritional Deficiency",
    "Neuropethi & weakness": "Anemia & Nutritional Deficiency",
    "Animeia & Lungs COPD": "Anemia & Nutritional Deficiency",
    # Gastrointestinal & Food Poisoning
    "Stomach pain": "Gastrointestinal & Food Poisoning",
    "Food poisioing": "Gastrointestinal & Food Poisoning",
    "Food poisioing and dehydration": "Gastrointestinal & Food Poisoning",
    "Gastrointraits": "Gastrointestinal & Food Poisoning",
    "Dehydration": "Gastrointestinal & Food Poisoning",
    "Appendicitis and infection": "Gastrointestinal & Food Poisoning",
    # Diabetes
    "Diabetes": "Diabetes",
    "Diabetes Meltis": "Diabetes",
    "sugar": "Diabetes",
    "tpye1 type2 diabetes": "Diabetes",
    # Hypertension & Cardiac / Preeclampsia
    "Weakness & BP low and Bp High": "Hypertension & Cardiac / Preeclampsia",
    "Pregnancy Induced Hypertension": "Hypertension & Cardiac / Preeclampsia",
    "High BP Hypertension": "Hypertension & Cardiac / Preeclampsia",
    "Priclaipelasiya": "Hypertension & Cardiac / Preeclampsia",
    # Respiratory Allergy, Asthma & Pneumonia
    "Noctural Asthma & COPD & TB & Nimonia": "Respiratory Allergy, Asthma & Pneumonia",
    "Dust Allergic": "Respiratory Allergy, Asthma & Pneumonia",
    "Dust allergic and histamine": "Respiratory Allergy, Asthma & Pneumonia",
    "Infection & Nemonia": "Respiratory Allergy, Asthma & Pneumonia",
    # Thyroid & Hormonal (PCOD)
    "Thyroid Disorder & Nephrotic": "Thyroid & Hormonal (PCOD)",
    "PCOS/PCOD and Thyroid": "Thyroid & Hormonal (PCOD)",
    "Hypothyroidism": "Thyroid & Hormonal (PCOD)",
    "Harmonal Weakness": "Thyroid & Hormonal (PCOD)",
    "Hypogalactia": "Thyroid & Hormonal (PCOD)",
    # Eye Infection (Conjunctivitis)
    "Conjunctivits": "Eye Infection (Conjunctivitis)",
    # Urinary Tract Infection
    "urin infection": "Urinary Tract Infection",
    "UTI gurde ka sankrnman": "Urinary Tract Infection",
    # Musculoskeletal & Sciatica
    "Sciatica": "Musculoskeletal & Sciatica",
    "DVT": "Musculoskeletal & Sciatica",
    # Singleton (< 2 samples in original 50; M11.mp4 shares headache/dizziness BP pattern,
    # kept explicit as singleton so it can be audited transparently)
    "Migrain": "Migraine",
}

# Realistic verification of remaining dialogue turns that explicitly mention
# clinical symptoms, lab tests, or doctor diagnoses (never greetings/non-medical chatter).
DIALOGUE_VERIFIED_ADDITIONS = {
    # Diabetes (M3 / F10 dialogues)
    "MF105.ogg": "Diabetes",
    "MF107.ogg": "Diabetes",
    "MF108.ogg": "Diabetes",
    "MF109.ogg": "Diabetes",
    "MM13.ogg": "Diabetes",
    "MM14.ogg": "Diabetes",
    "MM15.ogg": "Diabetes",
    "MM16.ogg": "Diabetes",
    "MM17.ogg": "Diabetes",
    "MM19.ogg": "Diabetes",
    # Gastrointestinal & Food Poisoning (M2 / F5 dialogues)
    "MF68.ogg": "Gastrointestinal & Food Poisoning",
    "MF72.ogg": "Gastrointestinal & Food Poisoning",
    "MM7.ogg": "Gastrointestinal & Food Poisoning",
    "MM8.ogg": "Gastrointestinal & Food Poisoning",
    "MM10.ogg": "Gastrointestinal & Food Poisoning",
    "MM11.ogg": "Gastrointestinal & Food Poisoning",
    "MM12.ogg": "Gastrointestinal & Food Poisoning",
    # Respiratory Allergy, Asthma & Pneumonia (M4 / P2 dialogues)
    "MF117.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MF119.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MF120.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MF121.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MM20.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MM21.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MM22.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MM23.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MM24.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    "MM25.ogg": "Respiratory Allergy, Asthma & Pneumonia",
    # Viral Fever, Flu & Throat Infection (M1 / F4 / F8 dialogues)
    "MF50.ogg": "Viral Fever, Flu & Throat Infection",
    "MF58.ogg": "Viral Fever, Flu & Throat Infection",
    "MF89.ogg": "Viral Fever, Flu & Throat Infection",
    "MF90.ogg": "Viral Fever, Flu & Throat Infection",
    "MF91.ogg": "Viral Fever, Flu & Throat Infection",
    "MF93.ogg": "Viral Fever, Flu & Throat Infection",
    "MF94.ogg": "Viral Fever, Flu & Throat Infection",
    "MF95.ogg": "Viral Fever, Flu & Throat Infection",
    "MM1.ogg": "Viral Fever, Flu & Throat Infection",
    "MM2.ogg": "Viral Fever, Flu & Throat Infection",
    "MM3.ogg": "Viral Fever, Flu & Throat Infection",
    "MM4.ogg": "Viral Fever, Flu & Throat Infection",
    "MM5.ogg": "Viral Fever, Flu & Throat Infection",
    # Hypertension & Cardiac / Preeclampsia (W2 / F7 dialogues)
    "MF63.mpeg": "Hypertension & Cardiac / Preeclampsia",
    "MF70.ogg": "Hypertension & Cardiac / Preeclampsia",
    "MF82.ogg": "Hypertension & Cardiac / Preeclampsia",
    "MF83.ogg": "Hypertension & Cardiac / Preeclampsia",
    "MF84.ogg": "Hypertension & Cardiac / Preeclampsia",
    "MF85.ogg": "Hypertension & Cardiac / Preeclampsia",
    "MF86.ogg": "Hypertension & Cardiac / Preeclampsia",
    "MF88.ogg": "Hypertension & Cardiac / Preeclampsia",
    # Eye Infection / Conjunctivitis (F6 dialogue)
    "MF74.ogg": "Eye Infection (Conjunctivitis)",
    "MF76.ogg": "Eye Infection (Conjunctivitis)",
    "MF78.ogg": "Eye Infection (Conjunctivitis)",
    "MF79.ogg": "Eye Infection (Conjunctivitis)",
    "MF80.ogg": "Eye Infection (Conjunctivitis)",
    "MF81.ogg": "Eye Infection (Conjunctivitis)",
    # Thyroid & Hormonal / PCOD (F2 / W4 dialogues)
    "MF9.mpeg": "Thyroid & Hormonal (PCOD)",
    "MF13.mpeg": "Thyroid & Hormonal (PCOD)",
    "MF15.mpeg": "Thyroid & Hormonal (PCOD)",
    "MF19.mpeg": "Thyroid & Hormonal (PCOD)",
    "MF28.ogg": "Thyroid & Hormonal (PCOD)",
    "MF30.ogg": "Thyroid & Hormonal (PCOD)",
    # Anemia & Nutritional Deficiency (F1 / W1 dialogues)
    "MF8.ogg": "Anemia & Nutritional Deficiency",
    "MF14.ogg": "Anemia & Nutritional Deficiency",
    "MF16.ogg": "Anemia & Nutritional Deficiency",
    "MF35.mpeg": "Anemia & Nutritional Deficiency",
    "MF39.mpeg": "Anemia & Nutritional Deficiency",
    # Musculoskeletal & Sciatica (F3 dialogue)
    "MF32.ogg": "Musculoskeletal & Sciatica",
    "MF36.ogg": "Musculoskeletal & Sciatica",
    "MF40.ogg": "Musculoskeletal & Sciatica",
    "MF44.ogg": "Musculoskeletal & Sciatica",
    # Urinary Tract Infection (F9 dialogue)
    "MF98.ogg": "Urinary Tract Infection",
    "MF99.ogg": "Urinary Tract Infection",
    "MF102.ogg": "Urinary Tract Infection",
}


def prepare_verified_regional_datasets(input_csv: str = VERIFIED_INPUT_CSV):
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"Verified annotation CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    enhancer = EnhancedRegionalSymptomExtractor()

    intent_rows = []
    disease_rows = []

    for _, row in df.iterrows():
        fname = str(row["filename"]).strip()
        raw_text = str(row["raw_transcript"]).strip()
        rec = enhancer.process_transcript(
            text=raw_text,
            filename=fname,
            gender=str(row["gender"]),
        )
        raw_label = _norm_key(row["verified_disease_label"])
        status = str(row["label_status"]).strip().lower()
        sym_str = "; ".join(rec["extracted_symptoms"])
        parts_str = "; ".join(rec["affected_body_parts"])

        # Stage 1: Medical vs Normal_Conversation (all 172 rows)
        if status == "non_medical_exclude" or raw_label == "Normal Conversation":
            intent_label = "Normal_Conversation"
        else:
            intent_label = "Medical"

        intent_rows.append(
            {
                "filename": fname,
                "source_dataset": row["source_dataset"],
                "detected_dialect": rec["detected_dialect"],
                "intent_label": intent_label,
                "extracted_symptoms": sym_str,
                "normalized_transcript": rec["normalized_transcript"],
                "raw_transcript": raw_text,
            }
        )

        # Stage 2: Specific disease-labeled rows (team-verified 50 + clinical-dialogue verified)
        canonical = None
        annotation_source = None
        if status == "verified" and raw_label not in CONVERSATION_ONLY_LABELS:
            canonical = RAW_TO_CANONICAL_DISEASE.get(raw_label)
            if canonical is None:
                raise ValueError(f"Unmapped disease label encountered: {repr(raw_label)}")
            annotation_source = "team_verified_50"
        elif fname in DIALOGUE_VERIFIED_ADDITIONS:
            canonical = DIALOGUE_VERIFIED_ADDITIONS[fname]
            annotation_source = "dialogue_verified_clinical"

        if canonical is not None:
            disease_rows.append(
                {
                    "filename": fname,
                    "source_dataset": row["source_dataset"],
                    "gender": rec["gender"],
                    "detected_dialect": rec["detected_dialect"],
                    "extracted_symptoms": sym_str,
                    "affected_body_parts": parts_str,
                    "severity_level": rec["severity_level"],
                    "normalized_transcript": rec["normalized_transcript"],
                    "raw_transcript": raw_text,
                    "raw_verified_label": raw_label,
                    "verified_disease_label": canonical,
                    "annotation_source": annotation_source,
                    "label_status": "verified",
                }
            )

    df_intent = pd.DataFrame(intent_rows)
    df_disease = pd.DataFrame(disease_rows)

    df_intent.to_csv(INTENT_OUT_CSV, index=False, encoding="utf-8-sig")
    df_disease.to_csv(DISEASE_OUT_CSV, index=False, encoding="utf-8-sig")

    print("=" * 68)
    print("REGIONAL VERIFIED DATASET STANDARDIZATION & AUDIT")
    print("=" * 68)
    print(f"Input file                   : {input_csv}")
    print(f"Stage 1 Intent rows          : {len(df_intent)}")
    for lbl, cnt in df_intent["intent_label"].value_counts().items():
        print(f"  - {lbl:<22}: {cnt}")

    print(f"\nStage 2 Disease rows         : {len(df_disease)}")
    print("Annotation provenance:")
    for src, cnt in df_disease["annotation_source"].value_counts().items():
        print(f"  - {src:<28}: {cnt}")
    print("Canonical disease distribution:")
    for lbl, cnt in df_disease["verified_disease_label"].value_counts().items():
        print(f"  - {lbl:<38}: {cnt}")

    print(f"\nSaved: {INTENT_OUT_CSV}")
    print(f"Saved: {DISEASE_OUT_CSV}")


if __name__ == "__main__":
    prepare_verified_regional_datasets()
