"""
Sprint 5: Hybrid Dialect-Aware Disease Prediction & Intent Module
=================================================================
Integrates:
  1. Stage-1 Regional Intent Model (Medical vs Normal_Conversation)
  2. EnhancedRegionalSymptomExtractor (Hadoti & Marwari ASR + dialect NLP)
  3. Stage-2 Regional Disease Model (trained on verified Hadoti/Marwari rows)
  4. Dataset A Benchmark Model (Symptom2Disease SVM, 24 classes) as fallback/reference

Generates preliminary guidance in the user's detected dialect (Hadoti or Marwari)
with an explicit medical disclaimer.
"""

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DEFAULT_ARTIFACTS_DIR = os.path.join(SCRIPT_DIR, "artifacts")

for p in (SCRIPT_DIR, SOURCE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from nlp_processing.dialect_lexicon import DIALECT_STOPWORDS
from symptom_enhancer import (
    EnhancedRegionalSymptomExtractor,
    SYMPTOM_TO_CLINICAL_TEXT,
    format_symptoms_for_model,
)

MEDICAL_DISCLAIMER = (
    "Preliminary ML prediction only — NOT a confirmed medical diagnosis. "
    "Please consult a qualified doctor for medical advice."
)

REGIONAL_FILLER_WORDS = set(DIALECT_STOPWORDS) | {
    "डॉक्टर", "साब", "साहब", "सहाब", "साप", "जी", "हाँ", "हा", "हां",
    "रियो", "रही", "रहे", "लागे", "लाग", "होवे", "आवे", "जावे", "पड़े",
    "थाने", "महाने", "म्हाने", "थारो", "थारी", "मारो", "मारी", "मने", "मन",
}


class DiseasePredictor:
    """Loads saved Scikit-learn pipelines and performs dialect-aware predictions."""

    def __init__(self, artifacts_dir: str = DEFAULT_ARTIFACTS_DIR):
        self.pipeline_path = os.path.join(artifacts_dir, "best_disease_pipeline.joblib")
        self.meta_path = os.path.join(artifacts_dir, "model_metadata.json")
        self.regional_pipeline_path = os.path.join(artifacts_dir, "regional_disease_pipeline.joblib")
        self.intent_pipeline_path = os.path.join(artifacts_dir, "regional_intent_pipeline.joblib")

        if not os.path.exists(self.pipeline_path):
            raise FileNotFoundError(
                f"Trained pipeline not found at '{self.pipeline_path}'. "
                "Run 'python Source/disease_prediction/train_model.py' first."
            )

        self.pipeline = joblib.load(self.pipeline_path)
        self.regional_pipeline = (
            joblib.load(self.regional_pipeline_path) if os.path.exists(self.regional_pipeline_path) else None
        )
        self.intent_pipeline = (
            joblib.load(self.intent_pipeline_path) if os.path.exists(self.intent_pipeline_path) else None
        )

        self.metadata: Dict[str, Any] = {}
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        self.extractor = EnhancedRegionalSymptomExtractor()

    @staticmethod
    def _run_pipeline(pipe, text: str, top_k: int = 3) -> Dict[str, Any]:
        predicted = str(pipe.predict([text])[0])
        confidence: Optional[float] = None
        top_preds: List[Dict[str, Any]] = []
        if hasattr(pipe, "predict_proba"):
            probs = pipe.predict_proba([text])[0]
            ranked = sorted(zip(pipe.classes_, probs), key=lambda x: x[1], reverse=True)
            confidence = round(float(ranked[0][1]), 4)
            top_preds = [{"label": str(c), "probability": round(float(p), 4)} for c, p in ranked[:top_k]]
        return {"label": predicted, "confidence": confidence, "top_predictions": top_preds}

    def _predict_text(self, clean_text: str, top_k: int = 3) -> Dict[str, Any]:
        res = self._run_pipeline(self.pipeline, clean_text, top_k=top_k)
        return {
            "predicted_disease": res["label"],
            "confidence": res["confidence"],
            "top_predictions": [
                {"disease": item["label"], "probability": item["probability"]}
                for item in res["top_predictions"]
            ],
            "is_preliminary": True,
            "disclaimer": MEDICAL_DISCLAIMER,
            "model_input_text": clean_text,
        }

    @staticmethod
    def _format_regional_features(nlp_record: Dict[str, Any], strip_fillers: bool = True) -> str:
        norm_text = nlp_record["normalized_transcript"]
        if strip_fillers:
            norm_text = " ".join(
                w for w in norm_text.split() if w.strip("।,.?!- ") not in REGIONAL_FILLER_WORDS
            )
        syms = " ".join(nlp_record["extracted_symptoms"])
        parts = " ".join(nlp_record["affected_body_parts"])
        if strip_fillers:
            combined = f"{norm_text} {syms} {syms} {parts}"
        else:
            combined = f"{nlp_record['normalized_transcript']} {syms} {syms} {parts}"
        return re.sub(r"\s+", " ", combined).strip()

    @staticmethod
    def _build_dialect_reply(
        dialect: str,
        intent: str,
        symptoms: List[str],
        disease: Optional[str],
        confidence: Optional[float],
    ) -> str:
        if intent == "Normal_Conversation":
            if dialect == "Hadoti":
                return "राम-राम सा! मैं आपकी सेहत सूं जुड़ी मदद करण वास्ते हाजिर हूँ। अगर तबीयत ठीक नी होवे तो अपणी तकलीफ बताओ।"
            if dialect == "Marwari":
                return "खम्मा घणी / राम-राम सा! म्हैं थारी सेहत सूं जुड़ी मदद खातर तैयार हूँ। अगर कोई तकलीफ होवे तो खुल'र बताओ।"
            return "नमस्ते! मैं आपकी सेहत से जुड़ी शुरुआती जानकारी में मदद के लिए हूँ। अगर कोई शारीरिक तकलीफ हो तो बताइए।"

        if not symptoms:
            if dialect == "Hadoti":
                return "आपणी बात समझी, पर साफ लक्षण नी मिल्या। कृपया बुखार, खांसी, पेट दर्द या सिर दर्द जैसी तकलीफ थोड़ा और साफ बताओ।"
            if dialect == "Marwari":
                return "थारी बात समझ आयी, पण साफ लक्षण कोनी मिल्या। कृपया बुखार, खांसी, पेट में पीड या माथो दुखबा री तकलीफ साफ बताओ।"
            return "कृपया अपने लक्षण (जैसे बुखार, खांसी, पेट दर्द, चक्कर) स्पष्ट रूप से बताइए ताकि शुरुआती आकलन किया जा सके।"

        sym_text = ", ".join(symptoms)
        conf_pct = f"{confidence * 100:.1f}%" if confidence is not None else "N/A"
        if dialect == "Hadoti":
            return (
                f"समझ्या ग्या लक्षण: {sym_text}। शुरुआती अनुमान के हिसाब सूं '{disease}' (विश्वास स्तर: {conf_pct}) हो सके है। "
                "यो सिर्फ शुरुआती AI सलाह है, पक्की जांच और दवाई वास्ते नजदीकी डॉक्टर सूं जरूर मिलो।"
            )
        if dialect == "Marwari":
            return (
                f"समझ्या ग्या लक्षण: {sym_text}। शुरुआती अनुमान सूं '{disease}' (विश्वास स्तर: {conf_pct}) रो असर लाग सके है। "
                "यो केवल शुरुआती जानकारी है, पक्को इलाज और जांच वास्ते डॉक्टर साहब सूं जरूर सलाह ल्यो।"
            )
        return (
            f"पहचाने गए लक्षण: {sym_text}। शुरुआती अनुमान के अनुसार '{disease}' (confidence: {conf_pct}) संभावित हो सकता है। "
            "यह केवल प्रारंभिक जानकारी है, कृपया योग्य डॉक्टर से परामर्श अवश्य लें।"
        )

    def predict_from_features(
        self,
        extracted_symptoms: str,
        affected_body_parts: str = "",
        severity_level: str = "",
    ) -> Dict[str, Any]:
        """Predict disease from standardized symptom names or English symptom text."""
        raw = str(extracted_symptoms).strip()
        if not raw:
            raise ValueError("Input symptom text cannot be empty.")

        tokens = [t.strip() for t in raw.split(";") if t.strip()]
        if any(t in SYMPTOM_TO_CLINICAL_TEXT for t in tokens):
            parts = [p.strip() for p in str(affected_body_parts).split(";") if p.strip()]
            clean_text = format_symptoms_for_model(tokens, parts, str(severity_level).strip())
        else:
            combined = f"{raw} {affected_body_parts} {severity_level}".replace(";", " ")
            clean_text = " ".join(combined.split())

        if not clean_text:
            raise ValueError("Processed symptom text is empty.")
        return self._predict_text(clean_text)

    def predict_from_transcript(self, transcript: str) -> Dict[str, Any]:
        """Extract regional Hadoti/Marwari symptoms via NLP, then predict via Dataset A SVM."""
        if not transcript or not str(transcript).strip():
            raise ValueError("Transcript input cannot be empty.")

        nlp_record = self.extractor.process_transcript(transcript)
        symptoms = nlp_record["extracted_symptoms"]

        if not symptoms:
            return {
                "predicted_disease": None,
                "confidence": None,
                "top_predictions": [],
                "is_preliminary": True,
                "disclaimer": MEDICAL_DISCLAIMER,
                "nlp_record": nlp_record,
                "message": "No known clinical symptoms detected in the regional transcript.",
            }

        model_text = format_symptoms_for_model(
            extracted_symptoms=symptoms,
            affected_body_parts=nlp_record["affected_body_parts"],
            severity_level=nlp_record["severity_level"],
        )
        result = self._predict_text(model_text)
        result["nlp_record"] = nlp_record
        return result

    def predict_chat_turn(self, transcript: str) -> Dict[str, Any]:
        """
        Full Sprint 5->6 bridge: detects dialect & intent (Normal vs Medical),
        extracts regional symptoms, runs Regional + Public ML predictors, and
        returns a response in the user's detected dialect.
        """
        if not transcript or not str(transcript).strip():
            raise ValueError("Transcript input cannot be empty.")

        nlp_record = self.extractor.process_transcript(transcript)
        dialect = nlp_record["detected_dialect"]
        symptoms = nlp_record["extracted_symptoms"]

        # Stage 1: Intent detection
        intent = "Medical"
        intent_conf: Optional[float] = None
        if self.intent_pipeline is not None and not symptoms:
            intent_input = self._format_regional_features(nlp_record, strip_fillers=False)
            intent_res = self._run_pipeline(self.intent_pipeline, intent_input, top_k=2)
            intent = intent_res["label"]
            intent_conf = intent_res["confidence"]

        if intent == "Normal_Conversation" and not symptoms:
            reply = self._build_dialect_reply(dialect, "Normal_Conversation", [], None, None)
            return {
                "intent": "Normal_Conversation",
                "intent_confidence": intent_conf,
                "dialect": dialect,
                "predicted_disease": None,
                "confidence": None,
                "reply_text": reply,
                "nlp_record": nlp_record,
                "is_preliminary": True,
                "disclaimer": MEDICAL_DISCLAIMER,
            }

        if not symptoms:
            reply = self._build_dialect_reply(dialect, "Medical_No_Symptoms", [], None, None)
            return {
                "intent": "Medical_No_Symptoms",
                "intent_confidence": intent_conf,
                "dialect": dialect,
                "predicted_disease": None,
                "confidence": None,
                "reply_text": reply,
                "nlp_record": nlp_record,
                "is_preliminary": True,
                "disclaimer": MEDICAL_DISCLAIMER,
            }

        # Stage 2: Regional Disease Model + Dataset A Reference
        regional_pred = None
        if self.regional_pipeline is not None:
            reg_input = self._format_regional_features(nlp_record, strip_fillers=True)
            regional_pred = self._run_pipeline(self.regional_pipeline, reg_input, top_k=3)

        public_input = format_symptoms_for_model(
            extracted_symptoms=symptoms,
            affected_body_parts=nlp_record["affected_body_parts"],
            severity_level=nlp_record["severity_level"],
        )
        public_pred = self._run_pipeline(self.pipeline, public_input, top_k=3)

        # Prefer verified Regional Model when available with reasonable confidence; fallback to Public SVM
        if regional_pred is not None and (regional_pred["confidence"] or 0.0) >= 0.25:
            chosen_disease = regional_pred["label"]
            chosen_conf = regional_pred["confidence"]
            source_used = "regional_svm_model"
        else:
            chosen_disease = public_pred["label"]
            chosen_conf = public_pred["confidence"]
            source_used = "public_symptom2disease_svm"

        reply = self._build_dialect_reply(dialect, "Medical", symptoms, chosen_disease, chosen_conf)
        return {
            "intent": "Medical",
            "intent_confidence": intent_conf,
            "dialect": dialect,
            "predicted_disease": chosen_disease,
            "confidence": chosen_conf,
            "prediction_source": source_used,
            "regional_prediction": regional_pred,
            "public_prediction": public_pred,
            "reply_text": reply,
            "nlp_record": nlp_record,
            "is_preliminary": True,
            "disclaimer": MEDICAL_DISCLAIMER,
        }
