"""
Sprint 5: Complete Verification & Regional Validation Suite
==========================================================
Verifies:
  1. Dataset A & Dataset B preparation and strict separation.
  2. Saved model loading & metadata integrity (Dataset A benchmark).
  3. Regional training guard (blocks when Dataset B has 0 verified labels).
  4. Prediction from standardized English symptom text.
  5. End-to-end Hadoti & Marwari transcript validation (Dataset B -> NLP -> ML).
  6. Existing Sprint 1-4 regression checks (data_processing + nlp_processing).
"""

import os
import sys
import tempfile

import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
SOURCE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

for p in (SCRIPT_DIR, SOURCE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from data_processing.generate_transcripts_csv import generate_csv
from nlp_processing.symptom_extractor import RegionalSymptomExtractor
from nlp_processing.transformer_pipeline import RegionalTransformerPipeline
from predict import DiseasePredictor
from prepare_dataset import ANNOTATION_CSV, prepare_datasets
from train_model import train_disease_model


def check_dataset_preparation():
    print("\n[CHECK 1] Dataset A & Dataset B preparation + separation...")
    res = prepare_datasets()
    assert res["dataset_a"]["clean_count"] == 1153
    assert res["dataset_a"]["n_classes"] == 24
    assert res["dataset_b"]["total_before"] == 180
    assert res["dataset_b"]["total_after_dedup"] == 172
    assert res["dataset_b"]["enhanced_non_empty"] == 104
    print("  OK | Dataset A (1153 rows, 24 classes) and Dataset B (172 unique rows, 104 with symptoms) verified.")


def check_regional_training_guard():
    print("\n[CHECK 2] Regional dataset verified-label guard...")
    try:
        train_disease_model(data_path=ANNOTATION_CSV, dataset_mode="regional")
        raise AssertionError("Expected ValueError when 0 verified regional labels exist.")
    except ValueError as exc:
        print(f"  OK | Regional training guard active: {exc}")


def check_model_loading_and_symptom_predictions():
    print("\n[CHECK 3] Model loading, feature extraction, and symptom text predictions...")
    predictor = DiseasePredictor()
    assert predictor.metadata.get("best_model") == "SVM"
    assert predictor.pipeline is not None

    sample_inputs = [
        ("Standardized Diabetes", "Diabetes Symptoms", "", "Moderate"),
        ("Standardized UTI", "Urinary Burning & Pain", "Urinary Tract", "Severe"),
        ("Free-form Cold", "continuous sneezing runny nose chills high fever cough", "", ""),
    ]
    for label, sym, parts, sev in sample_inputs:
        res = predictor.predict_from_features(sym, parts, sev)
        assert res["predicted_disease"] is not None
        assert res["confidence"] is not None
        assert res["is_preliminary"] is True
        assert "NOT a confirmed medical diagnosis" in res["disclaimer"]
        print(f"  OK | {label:<22} -> {res['predicted_disease']} (conf={res['confidence']:.4f})")


def check_hadoti_and_marwari_transcripts():
    print("\n[CHECK 4] End-to-end Hadoti & Marwari transcript validation (Dataset B)...")
    predictor = DiseasePredictor()

    df_h = pd.read_csv(os.path.join(REPO_DIR, "Data", "Transcripts", "Hadoti", "hadoti_transcripts.csv")).set_index("filename")
    df_m = pd.read_csv(os.path.join(REPO_DIR, "Data", "Transcripts", "Marwari", "marwari_transcripts.csv")).set_index("filename")

    regional_cases = [
        ("Hadoti", "M1.m4a", str(df_h.loc["M1.m4a", "transcript"])),
        ("Hadoti", "M5.m4a", str(df_h.loc["M5.m4a", "transcript"])),
        ("Hadoti", "M11.mp4", str(df_h.loc["M11.mp4", "transcript"])),
        ("Hadoti", "M13.mp4", str(df_h.loc["M13.mp4", "transcript"])),
        ("Hadoti", "F9.m4a", str(df_h.loc["F9.m4a", "transcript"])),
        ("Marwari", "MF48.ogg", str(df_m.loc["MF48.ogg", "transcript"])),
        ("Marwari", "MF83.ogg", str(df_m.loc["MF83.ogg", "transcript"])),
        ("Marwari", "MF97.ogg", str(df_m.loc["MF97.ogg", "transcript"])),
        ("Marwari", "MM7.ogg", str(df_m.loc["MM7.ogg", "transcript"])),
        ("Marwari", "MM23.ogg", str(df_m.loc["MM23.ogg", "transcript"])),
    ]

    for dialect, fname, text in regional_cases:
        res = predictor.predict_from_transcript(text)
        syms = res["nlp_record"]["extracted_symptoms"]
        assert len(syms) > 0, f"Expected symptoms extracted for {fname}"
        assert res["predicted_disease"] is not None
        print(
            f"  OK | {dialect:<7} {fname:<10} | symptoms={syms} -> "
            f"prelim_pred={res['predicted_disease']} (conf={res['confidence']:.4f})"
        )

    # Check graceful handling when a greeting/non-symptom transcript is given
    greeting_res = predictor.predict_from_transcript(str(df_m.loc["MF2.ogg", "transcript"]))
    assert greeting_res["predicted_disease"] is None
    print(f"  OK | Greeting MF2.ogg handled safely: {greeting_res['message']}")

    print("\n[CHECK 4B] Hybrid Dialect-Aware Chat Turn (Intent + Regional + Public + Dialect Reply)...")
    assert predictor.intent_pipeline is not None, "Expected regional_intent_pipeline.joblib"
    assert predictor.regional_pipeline is not None, "Expected regional_disease_pipeline.joblib"

    chat_cases = [
        ("Hadoti Medical (M1)", str(df_h.loc["M1.m4a", "transcript"])),
        ("Hadoti Medical (M11)", str(df_h.loc["M11.mp4", "transcript"])),
        ("Hadoti Normal (M6)", str(df_h.loc["M6.m4a", "transcript"])),
        ("Marwari Medical (MF97)", str(df_m.loc["MF97.ogg", "transcript"])),
        ("Marwari Medical (MM23)", str(df_m.loc["MM23.ogg", "transcript"])),
        ("Marwari Greeting (MF2)", str(df_m.loc["MF2.ogg", "transcript"])),
    ]
    for label, text in chat_cases:
        c_res = predictor.predict_chat_turn(text)
        print(
            f"  OK | {label:<22} | dialect={c_res['dialect']:<19} | intent={c_res['intent']:<19} | "
            f"pred={str(c_res['predicted_disease']):<35} | src={c_res.get('prediction_source', '-')}"
        )
        print(f"       reply: {c_res['reply_text']}")


def check_sprint_1_to_4_regression():
    print("\n[CHECK 5] Sprint 1-4 regression checks (data_processing & nlp_processing)...")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_csv = os.path.join(tmpdir, "hadoti_test.csv")
        generate_csv([out_csv])
        df_gen = pd.read_csv(out_csv)
        assert len(df_gen) == 31, f"Expected 31 Hadoti transcripts, got {len(df_gen)}"

    base_ext = RegionalSymptomExtractor(use_transformers=False)
    rec = base_ext.process_transcript("दो दिन से बुखार और खांसी है")
    assert "Fever" in rec["extracted_symptoms"] and "Cough" in rec["extracted_symptoms"]

    tp = RegionalTransformerPipeline()
    sim = tp.compute_similarity("बुखार और खांसी", "बुखार खांसी")
    assert sim > 0.0
    print("  OK | Sprint 1-4 modules (generate_csv, RegionalSymptomExtractor, RegionalTransformerPipeline) intact.")


def main():
    check_dataset_preparation()
    check_regional_training_guard()
    check_model_loading_and_symptom_predictions()
    check_hadoti_and_marwari_transcripts()
    check_sprint_1_to_4_regression()
    print("\nALL SPRINT 5 & REGRESSION VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
