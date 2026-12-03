# Medical Disease Annotation Guidelines (Dataset B: Hadoti & Marwari)

## Purpose
The regional dataset (`Data/Transcripts/` and `Data/Processed/processed_symptoms.csv`) contains **180 audio transcripts** in Hadoti and Marwari, but **does not include medically verified disease labels**.
Dataset B is kept strictly separate from Dataset A (`Data/Public/Symptom2Disease.csv`). All regional disease annotations must be verified by a qualified medical expert before supervised regional training/validation.

## Dataset B Audit Summary
* **Raw Records (`processed_symptoms.csv`):** 180
* **Duplicate `raw_transcript` Rows Removed:** 8
* **Unique Records Remaining:** 172
* **Records with Extracted Symptoms (Sprint 4 Baseline):** 49 / 180
* **Records with Extracted Symptoms (Sprint 5 Enhanced Extractor):** 104 / 172
* **Verified Disease Labels Currently Available:** 0

## Utterance Categories
- `medical_symptom_utterance`: 104
- `short_dialogue_or_greeting`: 32
- `other_unmatched_utterance`: 30
- `non_medical_exclude_candidate`: 6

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
