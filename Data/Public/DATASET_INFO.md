# Public Medical Dataset Information (Dataset A)

## Overview
* **Dataset Name:** Symptom2Disease (`Symptom2Disease.csv`)
* **Original Source:** Kaggle (`niyarrbarman/symptom2disease`)
* **Downloaded Mirror URL:** `https://raw.githubusercontent.com/mistralai/cookbook/main/data/Symptom2Disease.csv`
* **License:** CC0: Public Domain
* **Role in Project:** **Dataset A** — used strictly for English symptom-to-disease baseline ML training and benchmark evaluation. Kept completely separate from **Dataset B** (Hadoti & Marwari regional corpus).

## Dataset Statistics & Preprocessing
* **Raw Records:** `1,200` rows, `3` columns (`Unnamed: 0`, `label`, `text`)
* **Missing Values:** `0`
* **Duplicate `text` Records Removed:** `47`
* **Clean Unique Records (`symptom2disease_clean.csv`):** `1,153` rows
* **Target Column:** `disease` (`24` classes, standardized to Title Case)
* **Feature Column:** `text` (cleaned natural-language English symptom descriptions)
* **Class Distribution:** `38` to `50` unique samples per disease class across 24 classes.

## Data Quality Limitations
1. **Not Clinically Audited EMRs:** Public symptom-to-disease descriptions do not represent verified hospital diagnoses or clinical ground truth.
2. **Language / Domain Gap:** Written in English rather than Hadoti or Marwari; benchmark accuracy on Dataset A **does not** measure clinical accuracy on rural Rajasthani patient speech.
3. **Preliminary Educational Use Only:** Models trained on this dataset provide preliminary educational predictions only and must not be used for real medical diagnosis.
