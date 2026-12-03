"""
Enhanced Regional Symptom Extractor (Sprint 5)
==============================================
Extends Sprint 4's RegionalSymptomExtractor and dialect lexicons without
modifying existing team members' files in Source/nlp_processing/.

Handles common Devanagari ASR transcription variations and additional
Hadoti/Marwari colloquial symptom expressions observed in the project corpus.
Note: Extracts symptom/clinical mentions only — never treats symptoms as
confirmed disease diagnoses.
"""

import os
import re
import sys
from typing import Any, Dict, List

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)

from nlp_processing.symptom_extractor import RegionalSymptomExtractor

# Common ASR / Devanagari spelling normalizations observed in Hadoti & Marwari transcripts
ASR_NORMALIZATION_RULES = [
    (r"भुखार", "बुखार"),
    (r"बुकार", "बुखार"),
    (r"दुक्रियो|दुके|दुखै|दुखो", "दुख"),
    (r"गबराट|घवराहट|घबराट", "घबराहट"),
    (r"मात्थो|मातो|मातों", "माथो"),
    (r"अंधारो|अन्धेरो|अंधेरो", "अंधेरो"),
    (r"सुझन", "सूजन"),
    (r"सुगर्री|सुगर|डायबर्टीज़|डायबिटीज", "शुगर"),
    (r"पिशाब|पेसाब", "पेशाब"),
    (r"टांसिल", "टॉन्सिल"),
    (r"पसलिया(?=\s|$|[।,.])", "पसलियां"),
    (r"छीका(?=\s|$|[।,.])|छींकां", "छींक"),
    (r"ठखावट|थकावट", "थकान"),
    (r"कमजूर", "कमजोर"),
    (r"आनियमित", "अनियमित"),
    (r"मावारी", "माहवारी"),
    (r"पीरियट्स|पीरियड्स", "पीरियड्स"),
    (r"पीसीयो\s*डिया", "पीसीओडी"),
    (r"थाइराइट", "थाइराइड"),
    (r"सास्वी|सास\b", "सांस"),
    (r"खांसी|खाँसी|खासी", "खांसी"),
    (r"जुखाम", "जुकाम"),
    (r"नाग\s*बहरी|नाक\s*भेरी", "नाक बह"),
]

# Additional regex patterns & regional symptom expressions layered over SYMPTOM_LEXICON
ADDITIONAL_SYMPTOM_PATTERNS: Dict[str, List[str]] = {
    "Fever": [r"ताप\s*आ", r"बुखार", r"कपकपी|ककंपी|कंपकंपी|ठंडिया\s*दुजणी"],
    "Cough": [r"खांसी|खोखली|बलगम|कफ", r"खास\s*सीतो\s*हड़की"],
    "Cold & Coryza": [r"जुकाम|छींक|नाक\s*बह|नाक\s*बंद|नाग\s*बहरी"],
    "Breathlessness": [r"सांस\s*(?:फूल|तेज|में\s*(?:दिक्कत|तकली|सीटी))", r"दम\s*(?:गुट|घुट)", r"पसलिया[ं]?\s*(?:भी\s*)?(?:चल|धस)", r"सीटी\s*जियान"],
    "Headache": [r"(?:माथा?|सिर).*?(?:दर्द|भारी|दुख|टीस)"],
    "Dizziness": [r"चक्कर|चक्करा", r"माथो.*?घूम", r"अंधेरो"],
    "Abdominal Pain": [r"(?:पेट|पेड़ू|सुंडी).*?(?:दर्द|दुख|मरोड़|मरोडर|ऐंठन|एठन|पीड|भारीपन|जलन)"],
    "Acidity & Indigestion": [r"एसिडिटी|गैस|खट्टी\s*डकार|खाटी\s*डकारा|बदहजमी|अपच"],
    "Nausea & Vomiting": [r"उल्टी|उल्टियां|ओक\s*(?:आवे|हो|रोकन)", r"जी\s*म[लि]चाव|जी\s*मिचला"],
    "Diarrhea": [r"दस्त|पेचिश"],
    "Body Ache & Weakness": [r"कमजोर|कमजोरी|थकान|सुस्ती|निढाल", r"(?:सरीर|बदन).*?(?:पीड|दर्द)|देह\s*में.*?जान\s*कोनी", r"हाथ\s*प[गक]\s*(?:ठंडा|दुज|कांप)"],
    "Backache": [r"कमर.*?(?:दर्द|दुख|रोधर्द)", r"साइटिका|रीडरी\s*डिस्क", r"नस\s*खिचन.*?(?:दर्द|पग\s*सुन)"],
    "Joint Pain": [r"जोड़ों\s*का\s*दर्द|घुटनों.*?(?:दर्द|सूजन)|गठिया|आर्थराइटिस"],
    "Urinary Burning & Pain": [r"पेशाब.*?(?:जलन|दर्द|बार|रुक)", r"मूतबा\s*भी\s*जानो", r"मूत्र\s*मारग|यूटीआई|e-uti"],
    "Skin Rash & Allergy": [r"खुजली|लाल\s*चकत्ते|दाने|दाना|एलर्जी|खसरा"],
    "Menstrual Disorder": [r"माहवारी|पीरियड्स.*?(?:नहीं\s*आवे|दर्द|देर)|पीसीओडी"],
    "Chest Pain & Cardiac Discomfort": [r"(?:सीने|सीना|छाती).*?(?:दर्द|भारीपन|जकड़न|धड़कन|घबराहट|इंफेक्शन)", r"घबराहट|दिलरो\s*दोरो"],
    "Hypertension Symptoms": [r"हाई\s*बीपी|ब्लड\s*प्रेशर|बीपी\s*(?:बढ़|हाई|थोड़ा\s*हाई|देड़|संभाल)|बीपीरी\s*तकलीब"],
    "Diabetes Symptoms": [r"शुगर|मधुमेह|फास्टिंग\s*शुगर|ज्यादा\s*तस|बार-?बार\s*प्यास"],
    "Sore Throat": [r"गल[ोा].*?(?:दुख|दर्द|खराश)|टॉन्सिल|निगलने\s*में\s*दर्द"],
    "Eye Infection": [r"आ[ं]?ख(?:्यां)?.*?(?:लाल|चिपकी|जलन|खुजली|पानी|आवण|चुन्दिया|खोलवी.*?मुश्किल)"],
    "Dental Problem": [r"दांत.*?(?:दर्द|झनझनाहट)|दाढ़\s*में\s*कीड़ा|मसूड़ों\s*से\s*खून|पायरिया"],
    "Swelling / Edema": [r"(?:पगा|पैरों|चेहरे|मूँ|मू)\s*में.*?सूजन", r"सूजन\s*आगी"],
    "Anemia / Low Hemoglobin Symptoms": [r"खून\s*री\s*कमी|खूनरी\s*कमी|हीमोग्लोबिन|पलका.*फिक्या"],
    "Thyroid / Metabolic Symptoms": [r"थाइराइड|वजन\s*(?:बिना\s*कारण|बढ़|घट)|थंड\s*भी\s*घणी\s*लागे"],
}

ADDITIONAL_BODY_PARTS: Dict[str, List[str]] = {
    "Head": [r"माथो|माथा|सिर"],
    "Throat": [r"गलो|गला|टॉन्सिल"],
    "Chest": [r"छाती|चातीज|सीने|सीना|पसलियां"],
    "Stomach / Abdomen": [r"पेट|सुंडी|नाभि|पेड़ू"],
    "Back / Spine": [r"कमर|रीडरी|रीढ़|पीठ"],
    "Joints / Limbs": [r"हाथ|पग|पगा|पैर|घुटने|जोड़"],
    "Eyes": [r"आख्यां|आख्या|आख|आंखें|पलका"],
    "Urinary Tract": [r"पेशाब|मूतबा|मूत्र"],
}

NON_MEDICAL_OR_GREETING_HINTS = [
    r"मोटरसाइकिल\s*पंचर",
    r"सब्जी\s*मंडी",
    r"पेपर\s*देवा",
    r"मामा\s*जिदनी",
    r"खेत\s*पर\s*जाऊंगा",
    r"बोलो\s*नी",
]

# Maps standardized regional symptom labels into English clinical phrases compatible
# with the TF-IDF vocabulary of Dataset A (Symptom2Disease).
SYMPTOM_TO_CLINICAL_TEXT: Dict[str, str] = {
    "Fever": "high fever temperature chills shivering",
    "Cough": "cough coughing phlegm mucus",
    "Cold & Coryza": "runny nose sneezing nasal congestion cold",
    "Breathlessness": "difficulty breathing shortness of breath breathlessness",
    "Headache": "headache head pain severe headache",
    "Dizziness": "dizziness loss of balance lightheaded",
    "Abdominal Pain": "abdominal pain stomach pain belly pain cramps",
    "Acidity & Indigestion": "acidity indigestion heartburn sour taste burning sensation",
    "Nausea & Vomiting": "nausea vomiting feeling sick",
    "Diarrhea": "diarrhea loose watery stools",
    "Body Ache & Weakness": "fatigue weakness muscle pain body ache tired",
    "Backache": "back pain lower back pain stiffness",
    "Joint Pain": "joint pain swollen joints stiffness painful walking",
    "Urinary Burning & Pain": "burning urination pain during urination frequent urges to urinate",
    "Skin Rash & Allergy": "skin rash itching red itchy patches",
    "Menstrual Disorder": "irregular menstruation hormonal imbalance period pain",
    "Chest Pain & Cardiac Discomfort": "chest pain chest tightness fast heart rate",
    "Hypertension Symptoms": "high blood pressure headache dizziness chest pain",
    "Diabetes Symptoms": "increased thirst frequent urination fatigue blurred vision",
    "Sore Throat": "sore throat throat pain swallowing pain",
    "Eye Infection": "watery itchy red eyes",
    "Dental Problem": "tooth pain gum bleeding sensitivity",
    "Swelling / Edema": "swollen feet swelling face",
    "Anemia / Low Hemoglobin Symptoms": "fatigue weakness pale skin dizziness breathlessness",
    "Thyroid / Metabolic Symptoms": "weight changes fatigue cold intolerance",
}


def format_symptoms_for_model(
    extracted_symptoms: List[str],
    affected_body_parts: List[str] = None,
    severity_level: str = "",
) -> str:
    """Expand standardized symptom labels into clinical English text for ML prediction."""
    phrases = []
    for sym in extracted_symptoms:
        phrases.append(SYMPTOM_TO_CLINICAL_TEXT.get(sym, sym))
    if affected_body_parts:
        phrases.extend(affected_body_parts)
    if severity_level:
        phrases.append(severity_level)
    return " ".join(" ".join(phrases).split())


class EnhancedRegionalSymptomExtractor:
    """Wraps RegionalSymptomExtractor with ASR normalization and dialectal regex matching."""

    def __init__(self):
        self.base_extractor = RegionalSymptomExtractor(use_transformers=False)

    @staticmethod
    def normalize_text(text: str) -> str:
        normalized = re.sub(r"[\r\n\t]+", " ", str(text)).strip()
        for pattern, replacement in ASR_NORMALIZATION_RULES:
            normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", normalized).strip()

    def extract_symptoms(self, raw_text: str, normalized_text: str) -> List[str]:
        # Start with Sprint 4 exact lexicon matches on both raw and normalized text
        detected = self.base_extractor.extract_symptoms(raw_text)
        for sym in self.base_extractor.extract_symptoms(normalized_text):
            if sym not in detected:
                detected.append(sym)

        # Apply regex patterns for dialectal & ASR variations
        combined_target = f"{raw_text} || {normalized_text}"
        for symptom, patterns in ADDITIONAL_SYMPTOM_PATTERNS.items():
            if symptom in detected:
                continue
            for pat in patterns:
                if re.search(pat, combined_target, flags=re.IGNORECASE):
                    detected.append(symptom)
                    break

        return detected

    def extract_body_parts(self, raw_text: str, normalized_text: str) -> List[str]:
        detected = self.base_extractor.extract_body_parts(raw_text)
        for part in self.base_extractor.extract_body_parts(normalized_text):
            if part not in detected:
                detected.append(part)

        combined_target = f"{raw_text} || {normalized_text}"
        for part, patterns in ADDITIONAL_BODY_PARTS.items():
            if part in detected:
                continue
            for pat in patterns:
                if re.search(pat, combined_target, flags=re.IGNORECASE):
                    detected.append(part)
                    break

        return detected

    @staticmethod
    def classify_utterance(raw_text: str, symptoms: List[str]) -> str:
        if symptoms:
            return "medical_symptom_utterance"
        for pat in NON_MEDICAL_OR_GREETING_HINTS:
            if re.search(pat, raw_text):
                return "non_medical_exclude_candidate"
        if len(raw_text.split()) <= 10:
            return "short_dialogue_or_greeting"
        return "other_unmatched_utterance"

    def process_transcript(self, text: str, filename: str = "", gender: str = "") -> Dict[str, Any]:
        raw_clean = re.sub(r"[\r\n\t]+", " ", str(text)).strip()
        normalized = self.normalize_text(raw_clean)

        dialect = self.base_extractor.detect_dialect(raw_clean)
        symptoms = self.extract_symptoms(raw_clean, normalized)
        body_parts = self.extract_body_parts(raw_clean, normalized)
        severity = self.base_extractor.extract_severity(normalized)
        duration = self.base_extractor.extract_duration(raw_clean)
        utterance_category = self.classify_utterance(raw_clean, symptoms)

        if symptoms:
            summary = f"Patient/dialogue mentions {', '.join(symptoms)} ({severity} severity, duration: {duration})."
        else:
            summary = "No specific clinical symptoms matched."

        return {
            "filename": filename,
            "gender": gender,
            "raw_transcript": raw_clean,
            "normalized_transcript": normalized,
            "detected_dialect": dialect,
            "extracted_symptoms": symptoms,
            "symptoms_count": len(symptoms),
            "affected_body_parts": body_parts,
            "severity_level": severity,
            "duration": duration,
            "utterance_category": utterance_category,
            "clinical_summary": summary,
        }
