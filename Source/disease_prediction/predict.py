"""
Sprint 5: Disease Prediction Inference Module
=============================================
Loads the saved Scikit-learn pipeline (best_disease_pipeline.joblib) and
integrates with EnhancedRegionalSymptomExtractor (wrapping Sprint 4's
RegionalSymptomExtractor) to support:
  1. Standardized symptom text / English clinical descriptions
  2. Hadoti transcripts
  3. Marwari transcripts

All outputs include a clear disclaimer that predictions are preliminary and
not a substitute for professional medical diagnosis.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional

import joblib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ARTIFACTS_DIR = os.path.join(SCRIPT_DIR, "artifacts")

if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from symptom_enhancer import (
    EnhancedRegionalSymptomExtractor,
    SYMPTOM_TO_CLINICAL_TEXT,
    format_symptoms_for_model,
)

MEDICAL_DISCLAIMER = (
    "Preliminary ML prediction only — NOT a confirmed medical diagnosis. "
    "Please consult a qualified doctor for medical advice."
)


class DiseasePredictor:
    """Loads saved Scikit-learn pipeline and predicts preliminary disease probabilities."""

    def __init__(self, artifacts_dir: str = DEFAULT_ARTIFACTS_DIR):
        self.pipeline_path = os.path.join(artifacts_dir, "best_disease_pipeline.joblib")
        self.meta_path = os.path.join(artifacts_dir, "model_metadata.json")

        if not os.path.exists(self.pipeline_path):
            raise FileNotFoundError(
                f"Trained pipeline not found at '{self.pipeline_path}'. "
                "Run 'python Source/disease_prediction/train_model.py' first."
            )

        self.pipeline = joblib.load(self.pipeline_path)
        self.metadata: Dict[str, Any] = {}
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        self.extractor = EnhancedRegionalSymptomExtractor()

    def _predict_text(self, clean_text: str, top_k: int = 3) -> Dict[str, Any]:
        predicted_disease = str(self.pipeline.predict([clean_text])[0])
        confidence: Optional[float] = None
        top_predictions: List[Dict[str, Any]] = []

        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([clean_text])[0]
            classes = list(self.pipeline.classes_)
            ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
            confidence = round(float(ranked[0][1]), 4)
            top_predictions = [
                {"disease": str(cls), "probability": round(float(prob), 4)}
                for cls, prob in ranked[:top_k]
            ]

        return {
            "predicted_disease": predicted_disease,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "is_preliminary": True,
            "disclaimer": MEDICAL_DISCLAIMER,
            "model_input_text": clean_text,
        }

    def predict_from_features(
        self,
        extracted_symptoms: str,
        affected_body_parts: str = "",
        severity_level: str = "",
    ) -> Dict[str, Any]:
        """
        Predict disease from standardized symptom names (semicolon-separated)
        or free-form English symptom text.
        """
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
        """Extract regional Hadoti/Marwari symptoms via NLP, then predict disease."""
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
