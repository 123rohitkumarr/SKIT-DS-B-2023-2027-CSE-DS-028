# Module: Disease Prediction ML Model (Sprint 5)

**Developer:** Rohit Kumar (ML & AI Lead) | **NLP Integration:** Sandeep Yadav  
**Project:** Early Health Disease Prediction using AI Chatbot (NLP-Based) for Hadoti & Marwari Language  
**Department:** CSE (Data Science), SKIT Jaipur

---

## 1. Implementation Status Summary

* **Implemented:** Complete preprocessing, regional symptom enhancement, leak-free Scikit-learn training pipeline, `DiseasePredictor` inference class, and verification suite.
* **Trained (Dataset A – Public Benchmark):** `best_disease_pipeline.joblib` (`TfidfVectorizer` + tuned `SVM`) trained on `1,153` deduplicated `Symptom2Disease` records (`24` disease classes).
* **Tested:** Executed dataset prep, 5-fold CV tuning, held-out test evaluation, `joblib` save/load, English symptom inference, Hadoti & Marwari regional extraction-to-prediction checks, and Sprint 1–4 regression checks.
* **Pending Expert Verification (Dataset B – Regional):** `0` medically verified disease labels exist for the `172` unique Hadoti/Marwari records. Regional clinical validation awaits review of `Data/Processed/disease_annotation_template.csv` by a qualified medical expert.

---

## 2. Dataset Audit & Preprocessing

### Dataset A – Public Medical Benchmark (`Data/Public/`)
* **Name & Source:** `Symptom2Disease` (`niyarrbarman/symptom2disease`, mirror: `https://raw.githubusercontent.com/mistralai/cookbook/main/data/Symptom2Disease.csv`)
* **License:** CC0: Public Domain
* **Preprocessing (`prepare_dataset.py`):**
  * Raw records: `1,200` (`0` missing values)
  * Duplicate `text` records removed: `47` (preventing train/test leakage)
  * Clean unique records: `1,153` across `24` standardized disease classes (`38`–`50` samples/class)

### Dataset B – Hadoti & Marwari Corpus (`Data/Processed/`)
* **Source:** Project voice transcripts (`31` Hadoti + `149` Marwari = `180` rows)
* **Preprocessing (`prepare_dataset.py` + `symptom_enhancer.py`):**
  * Duplicate `raw_transcript` rows removed: `8` → `172` unique records
  * Sprint 4 baseline symptom coverage: `49 / 180` (`27.2%`)
  * Sprint 5 enhanced symptom coverage (ASR normalization + dialectal regex): **`104 / 172` (`60.5%`)**
  * Remaining `68` unmatched records: `32` short greetings/questions, `30` unmatched/advice turns, `6` non-medical conversations
  * Verified disease labels: **`0`** (`166` `unlabeled`, `6` `non_medical_exclude`)

---

## 3. Model Architecture & Hyperparameter Tuning

`train_model.py` uses a leak-free Scikit-learn `Pipeline`:
1. **`TfidfVectorizer`** (`lowercase=True`, `stop_words='english'`, `sublinear_tf=True`)
2. **Classifier** (`LogisticRegression`, `RandomForestClassifier`, `SVC(probability=True)`, `MultinomialNB`)

* **Split:** `80%` train (`922` rows) / `20%` untouched held-out test (`231` rows), stratified across all 24 classes (`random_state=42`).
* **Tuning Methodology:** 5-fold `StratifiedKFold` `GridSearchCV` optimizing `f1_macro` strictly on the `922`-sample training split.

### Algorithm Comparison (5-Fold CV on Training Split)

| Algorithm | CV Macro F1 | CV Accuracy | Best Tuned Hyperparameters |
| :--- | :---: | :---: | :--- |
| **SVM (`SVC`, probability=True)** | **0.9671** | **0.9664** | `kernel='rbf', C=5.0, gamma='scale', class_weight='balanced', ngram_range=(1,2), min_df=1` |
| **Logistic Regression** | 0.9658 | 0.9653 | `C=5.0, class_weight='balanced', ngram_range=(1,1), min_df=1, max_features=None` |
| **Multinomial Naive Bayes** | 0.9589 | 0.9588 | `alpha=0.05, ngram_range=(1,2), min_df=1, max_features=None` |
| **Random Forest** | 0.9394 | 0.9414 | `n_estimators=250, max_depth=None, min_samples_split=2, class_weight='balanced', ngram_range=(1,1)` |

---

## 4. Final Held-Out Test Evaluation (`SVM`, 231 samples)

* **Accuracy:** `0.9654` (`96.54%`)
* **Precision (Macro / Weighted):** `0.9706` / `0.9694`
* **Recall (Macro / Weighted):** `0.9662` / `0.9654`
* **Macro F1-Score:** `0.9660`
* **Weighted F1-Score:** `0.9649`

**Class-wise Notes:**
* `18` of `24` classes achieved `1.00` F1-score on the held-out test split.
* Minor confusions occurred in `Chicken Pox` (`0.80` recall: 1 confused with `Dengue`, 1 with `Fungal Infection`), `Diabetes` (`0.80` recall: 1 confused with `Drug Reaction`, 1 with `Urinary Tract Infection`), `Peptic Ulcer Disease` (`0.80` recall: 2 confused with `Gastroesophageal Reflux Disease`), `Malaria` (`0.89` recall: 1 confused with `Dengue`), and `Drug Reaction` (`0.90` recall: 1 confused with `Hypertension`).
* Full `24x24` confusion matrix and classification report are stored in [artifacts/model_metadata.json](artifacts/model_metadata.json).

---

## 5. Limitations & Future Improvements

1. **Benchmark vs. Regional Truth:** Dataset A (`96.54%`) uses English symptom descriptions and does **not** prove clinical accuracy on Hadoti/Marwari speech.
2. **Class Coverage Mismatch:** Single-symptom regional utterances (e.g., isolated `Backache` in `F9.m4a` or `Sore Throat` in `MF48.ogg`) map imperfectly because Dataset A lacks standalone classes like `Tonsillitis` or `Lower Back Pain`.
3. **Medical Annotation Next Step:** Once a doctor reviews and populates `Data/Processed/disease_annotation_template.csv` (`label_status = verified`), re-train regionally via:
   ```bash
   python Source/disease_prediction/train_model.py --dataset-mode regional
   ```

---

## 6. Execution Commands

```bash
python Source/disease_prediction/prepare_dataset.py
python Source/disease_prediction/train_model.py
python Source/disease_prediction/verify_pipeline.py
```
