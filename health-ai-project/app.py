import os
import json
import uuid
import re
import logging
import threading
import concurrent.futures
from difflib import get_close_matches
from collections import Counter
from datetime import datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from markupsafe import Markup
import html as html_module
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import easyocr
import cv2
import numpy as np

# Configure detailed logging

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("HealthAI")

app = Flask(__name__)
app.secret_key = 'super_secret_health_key'

UPLOAD_FOLDER = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Thread-safe global EasyOCR reader singleton
ocr_lock = threading.Lock()
global_ocr_reader = None

def get_ocr_reader():
    global global_ocr_reader
    if global_ocr_reader is None:
        with ocr_lock:
            if global_ocr_reader is None:
                logger.info("Initializing EasyOCR Reader model...")
                try:
                    global_ocr_reader = easyocr.Reader(['en'])
                except Exception as err:
                    logger.error(f"EasyOCR Reader initialization failed: {err}")
                    raise err
    return global_ocr_reader

# Trigger reader initialization at startup
try:
    logger.info("Triggering EasyOCR Reader startup initialization...")
    get_ocr_reader()
except Exception as e:
    logger.warning(f"EasyOCR Reader startup initialization failed (will lazy load): {e}")


# SQLite Database Configuration
db_path = os.path.join(os.path.abspath(os.path.dirname(__file__)), 'health_ai.db')
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{db_path}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize Extensions
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'login_error'

DATA_FILE = 'data.json'

# --- Database Models ---

class User(db.Model, UserMixin):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)
    
    # Relationship to medical records
    records = db.relationship('MedicalRecord', backref='user', lazy=True, cascade="all, delete-orphan")

class MedicalRecord(db.Model):
    __tablename__ = 'medical_records'
    id = db.Column(db.String(36), primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    text = db.Column(db.Text, nullable=False)
    
    # Structured Record Type Schema
    record_type = db.Column(db.String(50), nullable=False, default='Personal Health Note')
    hospital = db.Column(db.String(100), nullable=True, default='Unknown Facility')
    city = db.Column(db.String(100), nullable=True)
    doctor_name = db.Column(db.String(100), nullable=True)
    doctor_specialization = db.Column(db.String(100), nullable=True)
    lab_name = db.Column(db.String(100), nullable=True)
    test_type = db.Column(db.String(100), nullable=True)
    
    _symptoms = db.Column(db.Text, nullable=True)     # Serialized JSON
    _medicines = db.Column(db.Text, nullable=True)    # Serialized JSON
    _other_terms = db.Column(db.Text, nullable=True)  # Serialized JSON
    is_saved = db.Column(db.Boolean, default=False)
    date = db.Column(db.String(20), nullable=False)

    @property
    def symptoms(self):
        return json.loads(self._symptoms) if self._symptoms else []

    @symptoms.setter
    def symptoms(self, value):
        self._symptoms = json.dumps(value)

    @property
    def medicines(self):
        return json.loads(self._medicines) if self._medicines else []

    @medicines.setter
    def medicines(self, value):
        self._medicines = json.dumps(value)

    @property
    def other_terms(self):
        return json.loads(self._other_terms) if self._other_terms else []

    @other_terms.setter
    def other_terms(self, value):
        self._other_terms = json.dumps(value)

# --- Flask-Login User Loader ---
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- Entity extraction vocabulary (handwritten OCR tuned) ---
symptoms_vocab = [
    'dental pain', 'gum pain', 'throat infection', 'sore throat', 'chest pain',
    'stomach pain', 'abdominal pain', 'body pain', 'joint pain', 'back pain',
    'high blood pressure', 'low bp', 'breathing issue', 'headache', 'swelling',
    'fever', 'cough', 'cold', 'pain', 'throat', 'infection', 'weakness',
    'fatigue', 'dizziness', 'vomiting', 'nausea', 'diarrhea', 'allergy',
    'sugar', 'diabetes', 'asthma', 'hypertension', 'hypotension', 'migraine',
    'acid reflux', 'gerd', 'sinusitis', 'constipation', 'influenza', 'flu',
    'tonsillitis', 'bronchitis', 'pneumonia', 'gastritis', 'arthritis', 'covid-19'
]

medicines_vocab = [
    'paracetamol', 'ibuprofen', 'aspirin', 'azithromycin', 'amoxicillin',
    'doxycycline', 'cetirizine', 'metformin', 'insulin', 'cough syrup',
    'antibiotics', 'painkiller', 'diclofenac', 'omeprazole', 'pantoprazole',
    'levocetirizine', 'montelukast', 'amoxiclav', 'cefixime', 'ofloxacin',
    'atorvastatin', 'simvastatin', 'lisinopril', 'amlodipine', 'metoprolol',
    'albuterol', 'gabapentin', 'sildenafil', 'ciprofloxacin', 'cephalexin',
    'ranitidine', 'famotidine', 'prednisone', 'fluticasone', 'tramadol',
    'losartan', 'hydrochlorothiazide', 'clopidogrel'
]

medical_suffixes = [
    'mycin', 'cillin', 'statin', 'pril', 'olol', 'sartan', 'prazole',
    'dipine', 'nazole', 'vir', 'pam', 'cycline', 'profen', 'mol', 'zole'
]

medicine_form_words = {
    'tab', 'tablet', 'tabs', 'tablets', 'cap', 'capsule', 'capsules',
    'syrup', 'gel', 'ointment', 'cream', 'drops', 'inj', 'injection'
}

dosage_units = {'mg', 'ml', 'gm', 'g', 'mcg', 'iu'}

doctor_name_stopwords = {
    'tab', 'tablet', 'cap', 'capsule', 'syrup', 'gel', 'ointment', 'mg', 'ml',
    'patient', 'name', 'age', 'rx', 'date', 'days', 'bd', 'tds', 'od', 'hs',
    'fever', 'pain', 'cough', 'hospital', 'clinic', 'prescription', 'medicine'
}

ocr_typo_fixes = {
    'hcspital': 'hospital', 'hospita1': 'hospital', 'precripticn': 'prescription',
    'prescripticn': 'prescription', 'paracetamo1': 'paracetamol', 'fevar': 'fever',
    'c0ugh': 'cough', 'headach': 'headache', 'tab1et': 'tablet', 'tabiet': 'tablet',
    'capsu1e': 'capsule', 'd0ctor': 'doctor', 'docter': 'doctor', 'sharrna': 'sharma',
    'arnan': 'aman',
}

placeholder_entities = {
    'possible symptoms', 'possible medicines', 'possible doctor',
    'possible city', 'possible clinic', 'possible hospital',
    'possible specialization', 'possible test', 'not detected',
    'unknown facility'
}

def sanitize_metadata_field(val):
    if not val:
        return ""
    val_clean = str(val).strip()
    if val_clean.lower() in placeholder_entities:
        return ""
    return val_clean


def preprocess_prescription(file_path):
    """
    Lightweight OpenCV image preprocessing pipeline.
    Converts the image to grayscale and resizes it to a max width of 1200px (preserving aspect ratio).
    """
    logger.info("Image preprocessing started")
    try:
        img = cv2.imread(file_path)
        if img is None:
            logger.warning("Failed to read image during preprocessing")
            return file_path
        
        h, w = img.shape[:2]
        
        # Resize if width > 1200px
        if w > 1200:
            scale = 1200.0 / w
            new_w = 1200
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            logger.info(f"Resized image to 1200x{new_h} maintaining aspect ratio")
        
        # Grayscale conversion
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Overwrite image file
        cv2.imwrite(file_path, gray)
        logger.info("Image preprocessing completed (converted to grayscale)")
        return file_path
    except Exception as e:
        logger.error(f"Error in OpenCV preprocessing: {e}", exc_info=True)
        return file_path


def clean_ocr_text(text):
    if not text:
        return ""
    cleaned = re.sub(r'[^a-zA-Z0-9\s\.\,\-\/]', ' ', text)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def normalize_handwriting_ocr(text):
    """Normalize common handwritten OCR quirks before entity parsing."""
    if not text:
        return ""
    normalized = clean_ocr_text(text).lower()
    for wrong, right in ocr_typo_fixes.items():
        normalized = normalized.replace(wrong, right)
    normalized = re.sub(r'\bd\s+r\.?\b', 'dr', normalized)
    normalized = re.sub(r'\bdr\s*\.\s*', 'dr ', normalized)
    normalized = re.sub(r'\bdoct0r\b', 'doctor', normalized)
    normalized = re.sub(r'\bdocter\b', 'doctor', normalized)
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    return normalized


def _title_name(name):
    if not name:
        return None
    parts = [p.capitalize() for p in name.split() if p]
    if not parts:
        return None
    return ' '.join(parts)


def _is_probable_name_token(token):
    if not token or len(token) < 2:
        return False
    if token in doctor_name_stopwords:
        return False
    if token.isdigit():
        return False
    if any(u in token for u in dosage_units):
        return False
    if any(token.endswith(s) for s in medical_suffixes if len(s) > 3):
        return False
    alpha_ratio = sum(c.isalpha() for c in token) / len(token)
    return alpha_ratio >= 0.7


def extract_doctor_name(text_lower):
    """Detect doctor names after dr / dr. / doctor, tolerant of imperfect OCR."""
    candidates = []

    inline_patterns = [
        r'\b(?:dr\.?|doctor)\s*[:\-]?\s*([a-z]{2,20}(?:\s+[a-z]{2,20}){0,2})',
        r'\b([a-z]{2,20}(?:\s+[a-z]{2,20}){0,2})\s+(?:md|bds|mbbs|mds)\b',
    ]
    for pattern in inline_patterns:
        for match in re.finditer(pattern, text_lower):
            raw = match.group(1).strip()
            tokens = [t for t in raw.split() if _is_probable_name_token(t)]
            if tokens:
                candidates.append(' '.join(tokens[:3]))

    words = re.findall(r'\b\w+\b', text_lower)
    for i, word in enumerate(words):
        if re.match(r'^dr\.?$', word) or word == 'doctor':
            name_tokens = []
            for j in range(i + 1, min(i + 4, len(words))):
                nxt = words[j]
                if nxt in ('md', 'bds', 'mbbs', 'mds'):
                    break
                if not _is_probable_name_token(nxt):
                    break
                name_tokens.append(nxt)
            if name_tokens:
                candidates.append(' '.join(name_tokens))

    if not candidates:
        return None

    best = max(candidates, key=lambda c: (len(c.split()), len(c)))
    return _title_name(best)


def _near_form_medicine_candidates(words):
    """Words adjacent to tab/tablet/cap/syrup/gel/ointment/mg/ml markers."""
    confident = set()
    possible = set()
    for i, word in enumerate(words):
        if len(word) < 3 or not word.isalpha():
            continue

        window = words[max(0, i - 2): i + 3]
        has_form = any(w in medicine_form_words or w in dosage_units for w in window)
        if not has_form:
            continue

        if word in medicine_form_words or word in dosage_units:
            continue
        if word in doctor_name_stopwords:
            continue

        if i > 0 and words[i - 1] in medicine_form_words:
            confident.add(word)
        elif i < len(words) - 1 and words[i + 1] in medicine_form_words:
            confident.add(word)
        elif any(w in dosage_units for w in window):
            confident.add(word)
        else:
            possible.add(word)

    for pattern in [
        r'\b([a-z]{3,18})\s+\d+(?:\.\d+)?\s*(?:mg|ml|gm|g|mcg)\b',
        r'\b([a-z]{3,18})\s+\d+(?:mg|ml)\b',
        r'\b(?:tab|tablet|cap|capsule|syrup|gel|ointment)\s+([a-z]{3,18})\b',
        r'\b([a-z]{3,18})\s+(?:tab|tablet|cap|capsule|syrup|gel|ointment)\b',
    ]:
        for match in re.finditer(pattern, ' '.join(words)):
            name = match.group(1)
            if _is_probable_name_token(name) and name not in doctor_name_stopwords:
                confident.add(name)

    return confident, possible


def extract_entities(text):
    """
    Advanced medical entity parsing from OCR text.
    Returns: symptoms, confident medicines, possible medicines, other terms.
    """
    logger.info("Entity Extraction Started")
    text_lower = normalize_handwriting_ocr(text)
    symptoms = set()
    medicines = set()
    possible_medicines = set()
    other_terms = set()

    for phrase in sorted(symptoms_vocab, key=len, reverse=True):
        if phrase in text_lower:
            symptoms.add(phrase)

    for med in medicines_vocab:
        if med in text_lower:
            medicines.add(med)

    words = re.findall(r'\b[a-z]{2,20}\b', text_lower)
    tokens = list(words)
    for i in range(len(words) - 1):
        tokens.append(f"{words[i]} {words[i+1]}")
    for i in range(len(words) - 2):
        tokens.append(f"{words[i]} {words[i+1]} {words[i+2]}")

    fuzzy_symptom_cutoff = 0.62
    fuzzy_medicine_cutoff = 0.68
    for token in tokens:
        if len(token) < 4:
            continue
        sym_match = get_close_matches(token, symptoms_vocab, n=1, cutoff=fuzzy_symptom_cutoff)
        if sym_match:
            symptoms.add(sym_match[0])
        med_match = get_close_matches(token, medicines_vocab, n=1, cutoff=fuzzy_medicine_cutoff)
        if med_match:
            medicines.add(med_match[0])

    form_confident, form_possible = _near_form_medicine_candidates(words)
    medicines.update(form_confident)
    for candidate in form_possible:
        if candidate not in medicines:
            possible_medicines.add(candidate)

    for word in words:
        if len(word) < 5:
            continue
        if any(word.endswith(suffix) for suffix in medical_suffixes):
            if word in symptoms or word in medicines:
                continue
            medicines.add(word)
        elif len(word) >= 6 and word not in symptoms_vocab:
            close_med = get_close_matches(word, medicines_vocab, n=1, cutoff=0.58)
            if close_med and close_med[0] not in medicines:
                possible_medicines.add(close_med[0])

    if 'cough' in symptoms:
        cough_mentions = text_lower.count('cough')
        syrup_mentions = text_lower.count('cough syrup') + text_lower.count('syrup cough')
        if cough_mentions <= syrup_mentions:
            symptoms.discard('cough')

    for med in list(medicines):
        if med in symptoms:
            medicines.discard(med)
    for med in list(possible_medicines):
        if med in medicines or med in symptoms:
            possible_medicines.discard(med)

    # 1. Extract Dosages
    dosages = re.findall(r'\b\d+(?:\.\d+)?\s*(?:mg|ml|mcg|gm|g|iu)\b', text_lower)
    for d in dosages:
        other_terms.add(d.upper())
        
    # 2. Extract Frequencies
    freq_patterns = [
        r'\b(?:once|twice|thrice|three times|four times)\s+daily\b',
        r'\b(?:od|bd|tds|qid|hs|qds)\b',
        r'\b\d-\d-\d(?:-\d)?\b'
    ]
    for pat in freq_patterns:
        matches = re.findall(pat, text_lower)
        for m in matches:
            other_terms.add(m.upper())
            
    # 3. Extract Durations
    durations = re.findall(r'\b\d+\s*(?:day|days|week|weeks|month|months)\b', text_lower)
    for dur in durations:
        other_terms.add(dur.strip())

    logger.info("Entity Extraction Completed")
    return (
        sorted(symptoms),
        sorted(medicines),
        sorted(possible_medicines),
        sorted(other_terms),
    )


def parse_prescription_metadata(text, record_type):
    hospital = None
    city = None
    doctor_name = None
    doctor_specialization = None
    lab_name = None
    test_type = None

    specializations = [
        'dentist', 'cardiologist', 'cardiology', 'orthopaedic', 'orthopedic',
        'physician', 'dermatologist', 'dermatology', 'neurologist', 'neurology',
        'pediatrician', 'pediatrics', 'oncologist', 'gynecologist', 'ent specialist',
        'ophthalmologist', 'general medicine', 'general physician'
    ]
    cities = [
        'delhi', 'mumbai', 'jammu', 'bangalore', 'kolkata', 'chennai',
        'pune', 'hyderabad', 'srinagar', 'chandigarh'
    ]

    text_lower = normalize_handwriting_ocr(text)
    doctor_name = extract_doctor_name(text_lower)

    if doctor_name:
        for spec in specializations:
            spec_title = spec.title()
            if doctor_name.lower().endswith(spec):
                doctor_name = doctor_name[: -len(spec)].strip() or None
            if doctor_name and spec_title in doctor_name:
                doctor_name = doctor_name.replace(spec_title, '').strip() or None
        for deg in ('Md', 'Bds', 'Mbbs', 'Mds'):
            if doctor_name and doctor_name.endswith(deg):
                doctor_name = doctor_name[:-len(deg)].strip() or None

    for spec in specializations:
        if spec in text_lower:
            doctor_specialization = spec.title()
            break

    for c in cities:
        if c in text_lower:
            city = c.title()
            break

    facility_keywords = [
        'clinic', 'hospital', 'dental', 'medical', 'diagnostics', 'lab', 'care', 'centre', 'center'
    ]

    if record_type == 'Lab Report':
        # Up to 4 preceding words to capture lab name fully
        lab_match = re.search(
            r'\b([a-z0-9\.\-\&]+(?:\s+[a-z0-9\.\-\&]+){1,4}\s+(?:diagnostic|diagnostics|pathlabs|labs|lab|laboratory|clinic))\b',
            text_lower,
        )
        if lab_match:
            lab_name = lab_match.group(1).title()
        else:
            for kw in ('diagnostic', 'diagnostics', 'pathlabs', 'labs', 'lab', 'laboratory'):
                kw_match = re.search(
                    rf'\b([a-z0-9\.\-\&]+(?:\s+[a-z0-9\.\-\&]+){{1,4}}\s+{kw})\b',
                    text_lower,
                )
                if kw_match:
                    lab_name = kw_match.group(1).title()
                    break
    else:
        # Up to 4 preceding words to capture hospital name fully
        hosp_match = re.search(
            r'\b([a-z0-9\.\-\&]+(?:\s+[a-z0-9\.\-\&]+){1,4}\s+(?:hospital|clinic|dental|medical|diagnostics|lab|care|centre|center|health|diagnostic))\b',
            text_lower,
        )
        if hosp_match:
            hospital = hosp_match.group(1).title()
        else:
            for kw in facility_keywords:
                kw_match = re.search(
                    rf'\b([a-z0-9\.\-\&]+(?:\s+[a-z0-9\.\-\&]+){{1,4}}\s+{kw})\b',
                    text_lower,
                )
                if kw_match:
                    hospital = kw_match.group(1).title()
                    break

    test_keywords = [
        'complete blood count', 'cbc', 'thyroid profile', 'thyroid',
        'lipid profile', 'liver function test', 'lft', 'kidney function test', 'kft',
        'blood sugar', 'blood glucose', 'urine test', 'urinalysis', 'x-ray', 'chest x-ray'
    ]
    for tk in test_keywords:
        if tk in text_lower:
            test_type = tk.upper() if tk in ('cbc', 'lft', 'kft') else tk.title()
            break

    # Strictly return clean blank fields if metadata is not found or is placeholder
    return {
        'hospital': sanitize_metadata_field(hospital),
        'city': sanitize_metadata_field(city),
        'doctor_name': sanitize_metadata_field(doctor_name),
        'doctor_specialization': sanitize_metadata_field(doctor_specialization),
        'lab_name': sanitize_metadata_field(lab_name),
        'test_type': sanitize_metadata_field(test_type),
    }


# placeholder_entities and sanitizers are now defined near the top of the file.


def sanitize_entity_list(items):
    if not items:
        return []
    cleaned = []
    for item in items:
        if not item:
            continue
        if str(item).strip().lower() in placeholder_entities:
            continue
        cleaned.append(item)
    return cleaned


def highlight_ocr_text(text, medicines, possible_medicines):
    """Highlight medicine-like tokens in OCR output for the upload UI."""
    if not text:
        return Markup('')
    safe = html_module.escape(text)
    highlight_terms = set(sanitize_entity_list(medicines or []))
    highlight_terms.update(sanitize_entity_list(possible_medicines or []))
    for med in medicines_vocab:
        if med.lower() in text.lower():
            highlight_terms.add(med)
    for term in sorted(highlight_terms, key=len, reverse=True):
        if len(term) < 3:
            continue
        pattern = re.compile(r'\b' + re.escape(term) + r'\b', re.IGNORECASE)
        safe = pattern.sub(
            lambda m: f'<span class="ocr-med-highlight">{m.group(0)}</span>',
            safe,
        )
    safe = re.sub(
        r'(\d+(?:\.\d+)?\s*(?:mg|ml|mcg|gm|g)\b)',
        r'<span class="ocr-dose-highlight">\1</span>',
        safe,
        flags=re.IGNORECASE,
    )
    safe = re.sub(
        r'\b(tab|tablet|cap|capsule|syrup|gel|ointment)\b',
        r'<span class="ocr-form-highlight">\1</span>',
        safe,
        flags=re.IGNORECASE,
    )
    safe = safe.replace('\n', '<br>\n')
    return Markup(safe)


def build_health_summary(insights, saved_count, pending_count):
    """Short dynamic summary for dashboard mini insight card."""
    if insights:
        top = insights[0]
        return top.get('message', '')
    if pending_count > 0:
        return f"You have {pending_count} prescription{'s' if pending_count != 1 else ''} waiting for review in your vault."
    if saved_count > 0:
        return f"Your vault contains {saved_count} saved clinical record{'s' if saved_count != 1 else ''}. Upload a prescription to extract medicines and symptoms."
    return "Upload a handwritten prescription to start building your personal health timeline."


def generate_insights(records_list):
    all_symptoms = []
    for data in records_list:
        all_symptoms.extend(sanitize_entity_list(data.symptoms))
        
    symptom_counts = Counter(all_symptoms)
    
    insights = []
    for symp, count in symptom_counts.items():
        if count > 1:
            insights.append({
                'symptom': symp,
                'count': count,
                'message': f"Recurring symptom detected: {symp}",
                'precaution': f"Frequent {symp} detected. Suggest medical consultation."
            })
            
    return insights

# --- Database Initialization & Migration Logic ---

def migrate_existing_data():
    """Migrates user accounts and medical records from the old USERS dictionary and data.json file."""
    # Ensure default accounts exist
    default_users = {
        "admin@healthai.com": {"name": "Admin User", "pass": "password123"},
        "doctor@healthai.com": {"name": "Dr. Medical", "pass": "docpass"}
    }
    
    user_instances = {}
    for email, info in default_users.items():
        existing_user = User.query.filter_by(email=email).first()
        if not existing_user:
            hashed_pw = generate_password_hash(info["pass"], method='pbkdf2:sha256')
            new_user = User(full_name=info["name"], email=email, password_hash=hashed_pw)
            db.session.add(new_user)
            db.session.commit()
            user_instances[email] = new_user
            print(f"Created default user: {email}")
        else:
            user_instances[email] = existing_user

    # Migrate data.json records to the database
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, 'r') as f:
                records_data = json.load(f)
                
            migrated_count = 0
            for username, user_records in records_data.items():
                # Map usernames to emails
                target_email = "admin@healthai.com" if username == "admin" else "doctor@healthai.com"
                target_user = user_instances.get(target_email)
                
                if not target_user:
                    continue
                
                for record_id, record_info in user_records.items():
                    # Check if record already exists in database
                    existing_record = MedicalRecord.query.get(record_id)
                    if not existing_record:
                        fac = record_info.get("hospital", "Unknown Facility")
                        if fac == "General Clinic":
                            fac = "Unknown Facility"
                        new_record = MedicalRecord(
                            id=record_id,
                            user_id=target_user.id,
                            text=record_info.get("text", ""),
                            record_type=record_info.get("record_type", "Hospital Prescription" if fac != "Unknown Facility" else "Personal Health Note"),
                            hospital=fac,
                            is_saved=record_info.get("is_saved", True),
                            date=record_info.get("date", datetime.now().strftime("%d-%m-%Y"))
                        )
                        new_record.symptoms = record_info.get("symptoms", [])
                        new_record.medicines = record_info.get("medicines", [])
                        new_record.other_terms = record_info.get("other_terms", [])
                        
                        db.session.add(new_record)
                        migrated_count += 1
                        
            if migrated_count > 0:
                db.session.commit()
                print(f"Successfully migrated {migrated_count} records from data.json to SQLite database!")
        except Exception as e:
            print(f"Error migrating data: {e}")

    # Backfill and update empty properties for legacy records
    try:
        legacy_records = MedicalRecord.query.all()
        backfilled_count = 0
        for r in legacy_records:
            dirty = False
            if not r.record_type:
                if r.hospital and r.hospital != "General Clinic" and r.hospital != "Unknown Facility":
                    r.record_type = 'Hospital Prescription'
                else:
                    r.record_type = 'Personal Health Note'
                    r.hospital = 'Unknown Facility'
                dirty = True
                
            if r.hospital == "General Clinic":
                r.hospital = "Unknown Facility"
                dirty = True
                
            if dirty:
                backfilled_count += 1
                
        if backfilled_count > 0:
            db.session.commit()
            print(f"Backfilled structured record types for {backfilled_count} entries!")
    except Exception as e:
        print(f"Database column backfill failed: {e}")

# Build Database & Hot-Reload Schema Alterations
with app.app_context():
    db.create_all()
    
    # Hot-reload inspect / alter tables
    try:
        engine = db.engine
        from sqlalchemy import inspect
        inspector = inspect(engine)
        columns = [c['name'] for c in inspector.get_columns('medical_records')]
        
        new_cols = {
            'record_type': "VARCHAR(50) DEFAULT 'Personal Health Note'",
            'hospital': "VARCHAR(100) DEFAULT 'Unknown Facility'",
            'city': "VARCHAR(100) DEFAULT NULL",
            'doctor_name': "VARCHAR(100) DEFAULT NULL",
            'doctor_specialization': "VARCHAR(100) DEFAULT NULL",
            'lab_name': "VARCHAR(100) DEFAULT NULL",
            'test_type': "VARCHAR(100) DEFAULT NULL"
        }
        
        alters = []
        for col, sql_type in new_cols.items():
            if col not in columns:
                with engine.connect() as conn:
                    conn.execute(db.text(f"ALTER TABLE medical_records ADD COLUMN {col} {sql_type}"))
                    conn.commit()
                alters.append(col)
                
        if alters:
            print(f"Successfully added columns: {', '.join(alters)} to medical_records table.")
    except Exception as e:
        print(f"Dynamic database column alter check failed: {e}")
        
    migrate_existing_data()

# --- Authentication Routes ---

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
        
    if request.method == 'POST':
        full_name = request.form.get('full_name').strip()
        email = request.form.get('email').strip().lower()
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        if not full_name or not email or not password:
            flash("All fields are required.", "signup_error")
            return render_template('signup.html')
            
        if password != confirm_password:
            flash("Passwords do not match.", "signup_error")
            return render_template('signup.html')
            
        existing_user = User.query.filter_by(email=email).first()
        if existing_user:
            flash("An account with that email already exists.", "signup_error")
            return render_template('signup.html')
            
        # Secure Password Hashing
        hashed_pw = generate_password_hash(password, method='pbkdf2:sha256')
        new_user = User(full_name=full_name, email=email, password_hash=hashed_pw)
        
        db.session.add(new_user)
        db.session.commit()
        
        login_user(new_user)
        flash("Account created successfully! Welcome to your dashboard.", "success")
        return redirect(url_for('home'))
        
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('home'))
        
    if request.method == 'POST':
        email = request.form.get('email').strip().lower()
        password = request.form.get('password')
        
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password_hash, password):
            login_user(user)
            flash("Logged in successfully.", "success")
            return redirect(url_for('home'))
        else:
            flash("Invalid email or password.", "login_error")
            
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash("You have logged out successfully.", "success")
    return redirect(url_for('login'))

# --- Main Medical Record Dashboard Routes ---

@app.route('/', methods=['GET'])
@login_required
def home():
    edit_id = request.args.get('edit_id')
    edit_record = None
    if edit_id:
        edit_record = MedicalRecord.query.filter_by(id=edit_id, user_id=current_user.id).first()
        
    # Generate insights from all user's records
    user_records = MedicalRecord.query.filter_by(user_id=current_user.id).all()
    insights = generate_insights(user_records)
    
    # Load temp records
    temp_records_list = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=False).all()
    temp_records = {r.id: r for r in temp_records_list}
    
    # Load saved records
    saved_records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True).all()
    
    # Dashboard Metrics Calculations
    diseases_set = set()
    hospitals_set = set()
    
    for r in saved_records:
        symptoms = sanitize_entity_list(r.symptoms)
        disease_name = symptoms[0].capitalize() if symptoms else "Other"
        if disease_name.lower() in placeholder_entities:
            disease_name = "Other"
        diseases_set.add(disease_name)
        
        # Check facility names (skip Unknown Facility)
        if r.hospital and r.hospital != "Unknown Facility":
            hospitals_set.add(r.hospital.strip())
            
    total_diseases = len(diseases_set)
    total_hospitals = len(hospitals_set)
    total_records_saved = len(saved_records)
    
    # Latest 3 activities
    sorted_records = sorted(saved_records, key=lambda x: datetime.strptime(x.date, "%d-%m-%Y") if x.date else datetime.min, reverse=True)
    latest_activity = sorted_records[:3]
    pending_count = len(temp_records)
    health_summary = build_health_summary(insights, total_records_saved, pending_count)
    
    return render_template(
        'index.html', 
        temp_records=temp_records, 
        edit_id=edit_id, 
        edit_record=edit_record, 
        insights=insights[:3],
        health_summary=health_summary,
        total_diseases=total_diseases,
        total_hospitals=total_hospitals,
        total_records_saved=total_records_saved,
        pending_count=pending_count,
        latest_activity=latest_activity
    )

@app.route('/save', methods=['POST'])
@login_required
def save():
    try:
        record_text = request.form.get('medical_record')
        record_type = request.form.get('record_type', 'Personal Health Note').strip()
        record_id = request.form.get('record_id')
        
        # Parse conditional details with blank fields mapping instead of placeholders
        city = sanitize_metadata_field(request.form.get('city', '')) or None
        
        # Clean fallback mappings
        hospital_name = ''
        doctor_name = None
        doctor_specialization = None
        lab_name = None
        test_type = None

        if record_type in ['Hospital Prescription', 'Clinic Prescription']:
            hospital_name = sanitize_metadata_field(request.form.get('hospital', ''))
            doctor_name = sanitize_metadata_field(request.form.get('doctor_name', '')) or None
            doctor_specialization = sanitize_metadata_field(request.form.get('doctor_specialization', '')) or None
        elif record_type == 'Lab Report':
            lab_name = sanitize_metadata_field(request.form.get('lab_name', ''))
            hospital_name = lab_name
            test_type = sanitize_metadata_field(request.form.get('test_type', '')) or None
        else:  # Personal Health Note
            hospital_name = ''
            city = None
            
        if record_text:
            symptoms, medicines, possible_medicines, other_terms = extract_entities(record_text)
            symptoms = sanitize_entity_list(symptoms)
            medicines = sanitize_entity_list(medicines)
            possible_medicines = sanitize_entity_list(possible_medicines)
            other_terms = sanitize_entity_list(other_terms)
            if possible_medicines:
                medicines = sorted(set(medicines) | set(possible_medicines))
            
            if record_id:
                # Update existing
                record = MedicalRecord.query.filter_by(id=record_id, user_id=current_user.id).first()
                if record:
                    record.text = record_text
                    record.record_type = record_type
                    record.hospital = hospital_name
                    record.city = city
                    record.doctor_name = doctor_name
                    record.doctor_specialization = doctor_specialization
                    record.lab_name = lab_name
                    record.test_type = test_type
                    record.symptoms = symptoms
                    record.medicines = medicines
                    record.other_terms = other_terms
                    db.session.commit()
                    logger.info("Database Save Completed")
                    flash("Medical record updated successfully.", "success")
            else:
                # Create new unsaved/temporary record
                new_id = str(uuid.uuid4())
                new_record = MedicalRecord(
                    id=new_id,
                    user_id=current_user.id,
                    text=record_text,
                    record_type=record_type,
                    hospital=hospital_name,
                    city=city,
                    doctor_name=doctor_name,
                    doctor_specialization=doctor_specialization,
                    lab_name=lab_name,
                    test_type=test_type,
                    is_saved=False,
                    date=datetime.now().strftime("%d-%m-%Y")
                )
                new_record.symptoms = symptoms
                new_record.medicines = medicines
                new_record.other_terms = other_terms
                
                db.session.add(new_record)
                db.session.commit()
                logger.info("Database Save Completed")
                flash("Medical record analyzed and added to pending entries.", "success")
                
        logger.info("Response Sent")
        return redirect(url_for('home'))
    except Exception as e:
        logger.error(f"Error in save route: {e}", exc_info=True)
        flash("An error occurred while saving the record.", "error")
        return redirect(url_for('home'))

# --- Folder-Style Disease Catalog ---

@app.route('/diseases')
@login_required
def diseases():
    saved_records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True).all()
    
    disease_groups = {}
    for r in saved_records:
        symptoms = r.symptoms
        disease_name = symptoms[0].capitalize() if symptoms else "Other"
        
        if disease_name not in disease_groups:
            disease_groups[disease_name] = {
                'records': [],
                'hospitals': set(),
                'latest_date': None
            }
            
        disease_groups[disease_name]['records'].append(r)
        if r.hospital and r.hospital != 'Unknown Facility':
            disease_groups[disease_name]['hospitals'].add(r.hospital.strip())
            
        # Calc latest date
        try:
            r_date = datetime.strptime(r.date, "%d-%m-%Y")
            if not disease_groups[disease_name]['latest_date'] or r_date > disease_groups[disease_name]['latest_date']:
                disease_groups[disease_name]['latest_date'] = r_date
        except (ValueError, TypeError):
            pass
            
    # Format for template
    disease_folders = []
    for d_name, d_data in disease_groups.items():
        latest_date_str = d_data['latest_date'].strftime("%d-%m-%Y") if d_data['latest_date'] else "N/A"
        disease_folders.append({
            'name': d_name,
            'visit_count': len(d_data['records']),
            'hospital_count': len(d_data['hospitals']),
            'latest_visit': latest_date_str
        })
        
    return render_template('diseases.html', disease_folders=disease_folders)

# --- Dedicated Disease detail view with Hospital-wise Nesting ---

@app.route('/disease/<disease_name>')
@login_required
def disease_detail(disease_name):
    saved_records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True).all()
    
    # Filter matching disease
    disease_records = []
    for r in saved_records:
        symptoms = r.symptoms
        main_symptom = symptoms[0].capitalize() if symptoms else "Other"
        if main_symptom.lower() == disease_name.lower():
            disease_records.append(r)
            
    if not disease_records:
        flash(f"No records found for condition: {disease_name}", "error")
        return redirect(url_for('diseases'))
        
    # Group hospital-wise nested organization
    hospital_groups = {}
    for r in disease_records:
        h_name = r.hospital.strip() if r.hospital else "Unknown Facility"
        if h_name not in hospital_groups:
            hospital_groups[h_name] = []
        hospital_groups[h_name].append(r)
        
    return render_template('disease_detail.html', disease_name=disease_name, hospital_groups=hospital_groups)

# --- Structured Record Categories Listings ---

@app.route('/records/<record_category>')
@login_required
def record_category(record_category):
    category_mappings = {
        'hospital': 'Hospital Prescription',
        'clinic': 'Clinic Prescription',
        'lab': 'Lab Report',
        'personal': 'Personal Health Note'
    }
    
    if record_category not in category_mappings:
        return redirect(url_for('home'))
        
    full_type = category_mappings[record_category]
    records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True, record_type=full_type).all()
    
    # Sort in reverse chronological order
    sorted_records = sorted(records, key=lambda x: datetime.strptime(x.date, "%d-%m-%Y") if x.date else datetime.min, reverse=True)
    
    return render_template(
        'category_records.html',
        category=record_category,
        display_name=full_type,
        records=sorted_records
    )

# --- Dynamic Full-Text Search Route ---

@app.route('/search')
@login_required
def search():
    query = request.args.get('q', '').strip()
    results = []
    
    if query:
        # Search saved records containing the query in text, symptoms, medicines, hospitals, city, doctor or lab names
        saved_records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True).all()
        q_lower = query.lower()
        
        for r in saved_records:
            in_text = q_lower in r.text.lower()
            in_hospital = q_lower in (r.hospital or '').lower()
            in_city = q_lower in (r.city or '').lower()
            in_doctor = q_lower in (r.doctor_name or '').lower()
            in_spec = q_lower in (r.doctor_specialization or '').lower()
            in_lab = q_lower in (r.lab_name or '').lower()
            in_test = q_lower in (r.test_type or '').lower()
            in_symptoms = any(q_lower in s.lower() for s in r.symptoms)
            in_medicines = any(q_lower in m.lower() for m in r.medicines)
            
            if in_text or in_hospital or in_city or in_doctor or in_spec or in_lab or in_test or in_symptoms or in_medicines:
                results.append(r)
                
    return render_template('search.html', query=query, results=results)

# --- AI Clinical Safety Insights Page ---

@app.route('/insights')
@login_required
def insights():
    user_records = MedicalRecord.query.filter_by(user_id=current_user.id).all()
    insights = generate_insights(user_records)
    return render_template('insights.html', insights=insights)

# --- Prescription Scanning Mock View ---

@app.route('/upload_prescription', methods=['GET', 'POST'])
@login_required
def upload_prescription():
    is_ajax = request.headers.get('X-Requested-With') == 'XMLHttpRequest'
    
    # Safe defaults so GET /upload_prescription (and error cases) render cleanly.
    ocr_result = {}
    medicines = []
    extracted_text = ""
    highlighted_text = ""
    symptoms = []
    possible_medicines = []
    other_terms = []
    record_type = 'Hospital Prescription'
    hospital_val = ''
    city_val = ''
    doctor_name_val = ''
    doctor_specialization_val = ''
    lab_name_val = ''
    test_type_val = ''
    image_url = None
    confidence_percentage = None

    if request.method == 'POST':
        logger.info("Upload started")
        try:
            if 'prescription_file' not in request.files:
                if is_ajax:
                    return jsonify({'success': False, 'error': 'No file part provided.'})
                flash("No file part provided.", "error")
                return redirect(request.url)
                
            file = request.files['prescription_file']
            upload_type = request.form.get('upload_type', 'Hospital/Clinic Prescription')
            
            if file.filename == '':
                if is_ajax:
                    return jsonify({'success': False, 'error': 'No file selected.'})
                flash("No file selected.", "error")
                return redirect(request.url)
                
            # 1. Server-side File extension validation
            ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
            def allowed_file(filename):
                return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
                
            if not allowed_file(file.filename):
                if is_ajax:
                    return jsonify({'success': False, 'error': 'Invalid file format. Please upload PNG, JPG, or JPEG.'})
                flash("Invalid file format. Please upload PNG, JPG, or JPEG.", "error")
                return redirect(request.url)
                
            # 2. Server-side File size validation (15MB limit)
            file.seek(0, os.SEEK_END)
            file_size = file.tell()
            file.seek(0)  # Reset pointer
            if file_size > 15 * 1024 * 1024:
                if is_ajax:
                    return jsonify({'success': False, 'error': 'File size exceeds 15MB limit. Please upload a smaller image.'})
                flash("File size exceeds 15MB limit. Please upload a smaller image.", "error")
                return redirect(request.url)
                
            if file:
                filename = secure_filename(file.filename)
                unique_name = f"{uuid.uuid4()}_{filename}"
                static_uploads_dir = os.path.join(app.root_path, 'static', 'uploads')
                os.makedirs(static_uploads_dir, exist_ok=True)
                file_path = os.path.join(static_uploads_dir, unique_name)
                
                # Save the file
                file.save(file_path)
                logger.info("File saved")
                
                # Check for corruption / pixel dimension limits (> 6000x6000px)
                img_check = cv2.imread(file_path)
                if img_check is None:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    raise ValueError("The uploaded image is invalid or corrupted.")
                    
                ch, cw = img_check.shape[:2]
                if ch > 6000 or cw > 6000:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                    raise ValueError(f"Image dimensions ({cw}x{ch}) exceed the 6000x6000px limit.")
                
                del img_check
                
                # Perform advanced OpenCV image preprocessing (grayscales and resizes to 1200px)
                preprocess_prescription(file_path)
                
                # Get the thread-safe global EasyOCR reader
                reader = get_ocr_reader()
                
                logger.info("OCR started")
                ocr_start_time = datetime.now()
                
                # Direct native inference without ThreadPoolExecutor deadlock risk
                result = reader.readtext(file_path, detail=1)
                
                ocr_end_time = datetime.now()
                ocr_duration = (ocr_end_time - ocr_start_time).total_seconds()
                logger.info("OCR completed")
                logger.info(f"OCR duration: {ocr_duration:.2f} seconds")
                
                # Calculate real confidence and extract text, filtering out noise
                confidences = []
                extracted_lines = []
                for item in result:
                    if len(item) >= 3:
                        bbox, text, conf = item
                        if len(text.strip()) <= 2 and conf < 0.25:
                            continue
                        extracted_lines.append(text)
                        confidences.append(conf)
                        
                if confidences:
                    avg_confidence = sum(confidences) / len(confidences)
                else:
                    avg_confidence = 0.0
                extracted_text = "\n".join(extracted_lines)
                
                if not extracted_text or not extracted_text.strip():
                    raise ValueError("No readable text could be extracted from this image.")
                    
                extracted_text = clean_ocr_text(extracted_text)
                
                logger.info("Entity extraction started")
                symptoms, medicines, possible_medicines, other_terms = extract_entities(extracted_text)
                symptoms = sanitize_entity_list(symptoms)
                medicines = sanitize_entity_list(medicines)
                possible_medicines = sanitize_entity_list(possible_medicines)
                other_terms = sanitize_entity_list(other_terms)
                logger.info("Entity extraction completed")
                
                highlighted_text = highlight_ocr_text(extracted_text, medicines, possible_medicines)
                
                db_record_type = 'Hospital Prescription'
                if upload_type == 'Lab Report':
                    db_record_type = 'Lab Report'
                elif 'hospital' in extracted_text.lower():
                    db_record_type = 'Hospital Prescription'
                elif 'clinic' in extracted_text.lower():
                    db_record_type = 'Clinic Prescription'
                    
                metadata = parse_prescription_metadata(extracted_text, db_record_type)
                
                hospital_val = sanitize_metadata_field(metadata['hospital'])
                city_val = sanitize_metadata_field(metadata['city'])
                doctor_name_val = sanitize_metadata_field(metadata['doctor_name'])
                doctor_specialization_val = sanitize_metadata_field(metadata['doctor_specialization'])
                lab_name_val = sanitize_metadata_field(metadata['lab_name'])
                test_type_val = sanitize_metadata_field(metadata['test_type'])
                
                image_url = url_for('static', filename=f'uploads/{unique_name}')
                confidence_percentage = round(avg_confidence * 100)
                ocr_result = {'processed': True}
                
                logger.info("Response sent")
                if is_ajax:
                    return jsonify({
                        'success': True,
                        'extracted_text': extracted_text,
                        'highlighted_text': highlighted_text,
                        'record_type': db_record_type,
                        'hospital': hospital_val,
                        'city': city_val,
                        'doctor_name': doctor_name_val,
                        'doctor_specialization': doctor_specialization_val,
                        'lab_name': lab_name_val,
                        'test_type': test_type_val,
                        'symptoms': symptoms,
                        'medicines': medicines,
                        'possible_medicines': possible_medicines,
                        'other_terms': other_terms,
                        'image_url': image_url,
                        'confidence_score': confidence_percentage
                    })
                    
                return render_template(
                    'upload.html',
                    ocr_result=ocr_result,
                    extracted_text=extracted_text,
                    highlighted_text=highlighted_text,
                    record_type=db_record_type,
                    hospital=hospital_val,
                    city=city_val,
                    doctor_name=doctor_name_val,
                    doctor_specialization=doctor_specialization_val,
                    lab_name=lab_name_val,
                    test_type=test_type_val,
                    symptoms=symptoms,
                    medicines=medicines,
                    possible_medicines=possible_medicines,
                    other_terms=other_terms,
                    image_url=image_url,
                    confidence_score=confidence_percentage
                )
        except Exception as e:
            logger.error(f"OCR process failed: {e}", exc_info=True)
            try:
                if 'file_path' in locals() and os.path.exists(file_path):
                    os.remove(file_path)
            except Exception:
                pass
            
            err_msg = str(e) or "An error occurred during file scanning."
            if is_ajax:
                return jsonify({'success': False, 'error': err_msg})
            flash(err_msg, "error")
            return render_template(
                'upload.html',
                ocr_error=err_msg,
                ocr_result=ocr_result,
                medicines=medicines,
                extracted_text=extracted_text,
                highlighted_text=highlighted_text,
                record_type=record_type,
                hospital=hospital_val,
                city=city_val,
                doctor_name=doctor_name_val,
                doctor_specialization=doctor_specialization_val,
                lab_name=lab_name_val,
                test_type=test_type_val,
                symptoms=symptoms,
                possible_medicines=possible_medicines,
                other_terms=other_terms,
                image_url=image_url,
                confidence_score=confidence_percentage
            )
    return render_template(
        'upload.html',
        ocr_result=ocr_result,
        medicines=medicines,
        extracted_text=extracted_text,
        highlighted_text=highlighted_text,
        record_type=record_type,
        hospital=hospital_val,
        city=city_val,
        doctor_name=doctor_name_val,
        doctor_specialization=doctor_specialization_val,
        lab_name=lab_name_val,
        test_type=test_type_val,
        symptoms=symptoms,
        possible_medicines=possible_medicines,
        other_terms=other_terms,
        image_url=image_url,
        confidence_score=confidence_percentage
    )

# --- Profile Page with Metadata and Active Meds List ---

@app.route('/profile')
@login_required
def profile():
    saved_records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True).all()
    
    # Compute active/all medicines list
    all_medicines = set()
    diseases_set = set()
    hospitals_set = set()
    
    for r in saved_records:
        for m in r.medicines:
            all_medicines.add(m.capitalize())
        symptoms = r.symptoms
        disease_name = symptoms[0].capitalize() if symptoms else "Other"
        diseases_set.add(disease_name)
        if r.hospital and r.hospital != 'Unknown Facility':
            hospitals_set.add(r.hospital.strip())
            
    stats = {
        'total_records': len(saved_records),
        'total_diseases': len(diseases_set),
        'total_hospitals': len(hospitals_set),
        'medicines': sorted(list(all_medicines))
    }
    
    return render_template('profile.html', stats=stats)

# --- Records Operations Routing ---

@app.route('/my_records')
@login_required
def my_records():
    saved_records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True).all()
    
    grouped_records = {}
    for data in saved_records:
        symptoms = data.symptoms
        if symptoms:
            main_symptom = symptoms[0].capitalize()
        else:
            main_symptom = "Other"
            
        if main_symptom not in grouped_records:
            grouped_records[main_symptom] = []
            
        grouped_records[main_symptom].append(data)
        
    return render_template('my_records.html', grouped_records=grouped_records)

@app.route('/api/summary/<disease>')
@login_required
def api_summary(disease):
    disease_records = []
    user_records = MedicalRecord.query.filter_by(user_id=current_user.id, is_saved=True).all()
    
    for data in user_records:
        symptoms = data.symptoms
        if symptoms:
            main_symptom = symptoms[0].capitalize()
        else:
            main_symptom = "Other"
            
        if main_symptom == disease:
            disease_records.append(data)
            
    if not disease_records:
        return jsonify({'summary': "No records found."})
        
    try:
        disease_records.sort(key=lambda x: datetime.strptime(x.date, "%d-%m-%Y"))
    except ValueError:
        pass
        
    timeframe = request.args.get('timeframe', 'lifetime')
    filtered_records = []
    
    if timeframe == 'last_record':
        filtered_records = [disease_records[-1]]
    elif timeframe == 'last_30_days':
        thirty_days_ago = datetime.now() - timedelta(days=30)
        for r in disease_records:
            try:
                r_date = datetime.strptime(r.date, "%d-%m-%Y")
                if r_date >= thirty_days_ago:
                    filtered_records.append(r)
            except ValueError:
                pass
    else: 
        filtered_records = disease_records
        
    if not filtered_records:
        return jsonify({'summary': "No records found for the selected timeframe."})
        
    medicines_list = []
    for rec in filtered_records:
        medicines_list.extend(rec.medicines)
        
    count = len(filtered_records)
    
    if disease == "Other":
        disease_str = "an unspecified condition"
    else:
        disease_str = disease.lower()
        
    med_str = ""
    if medicines_list:
        med_counts = Counter(medicines_list)
        most_used_med = med_counts.most_common(1)[0][0]
        
        unique_meds = list(set(medicines_list))
        formatted_meds = []
        for m in unique_meds:
            if m == most_used_med:
                formatted_meds.append(f"<strong style=\"color: #6ee7b7;\">{m}</strong>")
            else:
                formatted_meds.append(m)
                
        med_str = f" and used {', '.join(formatted_meds)}"
        
    time_str = ""
    if timeframe == 'last_30_days':
        time_str = " in the last 30 days"
    elif timeframe == 'last_record':
        time_str = " in the most recent record"
        
    summary = f"Patient had {disease_str} {count} time{'s' if count > 1 else ''}{time_str}{med_str}."
    
    return jsonify({'summary': summary})

@app.route('/save_to_permanent/<record_id>', methods=['POST'])
@login_required
def save_to_permanent(record_id):
    try:
        record = MedicalRecord.query.filter_by(id=record_id, user_id=current_user.id).first()
        
        if record:
            record.is_saved = True
            record.date = datetime.now().strftime("%d-%m-%Y")
            db.session.commit()
            logger.info("Database Save Completed")
            flash('Record saved to history successfully.', 'success')
            
        logger.info("Response Sent")
        return redirect(url_for('home'))
    except Exception as e:
        logger.error(f"Error in save_to_permanent: {e}", exc_info=True)
        flash("An error occurred while saving the record.", "error")
        return redirect(url_for('home'))

@app.route('/delete/<record_id>', methods=['POST'])
@login_required
def delete(record_id):
    try:
        record = MedicalRecord.query.filter_by(id=record_id, user_id=current_user.id).first()
        
        if record:
            db.session.delete(record)
            db.session.commit()
            logger.info("Database Save Completed")
            flash('Record deleted successfully.', 'success')
            
        logger.info("Response Sent")
        return redirect(url_for('home'))
    except Exception as e:
        logger.error(f"Error in delete: {e}", exc_info=True)
        flash("An error occurred while deleting the record.", "error")
        return redirect(url_for('home'))

if __name__ == '__main__':
    # Disable the reloader on Windows to prevent WinError 10038/multiprocessing issues with EasyOCR/PyTorch
    app.run(debug=True, port=5001, use_reloader=False)
