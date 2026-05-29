"""
Flask API backend for Multiple Disease Prediction System.
Loads all ML models and provides REST endpoints for predictions and LLM integration.
"""

import json
import os
import pickle
import traceback

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from openai import OpenAI
from models import db, bcrypt, User, Profile, Prediction

app = Flask(__name__)
# Database Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///health_system.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JWT_SECRET_KEY'] = 'super-secret-key-change-this-in-production' # In a real app, use an env var
from datetime import timedelta
app.config['JWT_ACCESS_TOKEN_EXPIRES'] = timedelta(hours=24)

# Initialize Extensions
db.init_app(app)
bcrypt.init_app(app)
jwt = JWTManager(app)
CORS(app)

# Create tables on startup
with app.app_context():
    db.create_all()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")

client = None
if NVIDIA_API_KEY:
    try:
        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=NVIDIA_API_KEY,
        )
    except Exception as e:
        print(f"NVIDIA API init failed: {e}")

# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
MODEL_FILES = {
    "diabetes_model": os.path.join(BASE_DIR, "models", "diabetes_model.sav"),
    "heart_model": os.path.join(BASE_DIR, "models", "heart_disease_model.sav"),
    "breast_cancer_model": os.path.join(BASE_DIR, "models", "breast_cancer.sav"),
    "kidney_disease_model": os.path.join(BASE_DIR, "models", "kidney_disease_model.sav"),
    "lung_cancer_model": os.path.join(BASE_DIR, "models", "lung_cancer_model.sav"),
    "parkinsons_model": os.path.join(BASE_DIR, "models", "parkinsons_model.sav"),
    "liver_cancer_model": os.path.join(BASE_DIR, "models", "liver_cancer_model.sav"),
    "hepatitis_c_model": os.path.join(BASE_DIR, "models", "hepatitis_c_model.sav"),
    "asthma_model": os.path.join(BASE_DIR, "models", "asthma_model.sav"),
    "malaria_model": os.path.join(BASE_DIR, "models", "malaria_model.sav"),
    "alzheimers_model": os.path.join(BASE_DIR, "models", "alzheimers_model.sav"),
    "obesity_model": os.path.join(BASE_DIR, "models", "obesity_model.sav"),
    "epilepsy_model": os.path.join(BASE_DIR, "models", "epilepsy_model.sav"),
    "prostate_model": os.path.join(BASE_DIR, "models", "prostate_model.sav"),
    "cancer_risk_model": os.path.join(BASE_DIR, "models", "cancer_risk_model.sav"),
    "migraine_model": os.path.join(BASE_DIR, "models", "migraine_model.sav"),
    "tuberculosis_model": os.path.join(BASE_DIR, "models", "tuberculosis_model.sav"),
    "copd_model": os.path.join(BASE_DIR, "models", "copd_model.sav"),
    "cervical_model": os.path.join(BASE_DIR, "models", "cervical_model.sav"),
    "chronic_model": os.path.join(BASE_DIR, "models", "chronic_model.sav"),
    "liver_disease_model": os.path.join(BASE_DIR, "models", "liver_disease_model.sav"),
    "pneumonia_model": os.path.join(BASE_DIR, "models", "pneumonia_model.sav"),
    "general_disease_model": os.path.join(BASE_DIR, "models", "general_disease_model.sav"),
}

loaded_models = {}
failed_models = {}

for name, path in MODEL_FILES.items():
    try:
        with open(path, "rb") as f:
            loaded_models[name] = pickle.load(f)
    except FileNotFoundError:
        failed_models[name] = "file not found"
    except Exception as exc:
        failed_models[name] = str(exc)

print(f"Loaded {len(loaded_models)} models, {len(failed_models)} failed")
if failed_models:
    for n, r in failed_models.items():
        print(f"  FAIL: {n} -> {r}")


# ---------------------------------------------------------------------------
# Helper: generic predict with packaged model
# ---------------------------------------------------------------------------
def _predict_packaged(model_name, features, use_df=False, feature_cols=None, numerical_cols=None):
    """Run prediction on a packaged model (dict with 'model', 'scaler', etc.)."""
    data = loaded_models.get(model_name)
    if data is None:
        return {"error": f"Model {model_name} not loaded"}

    if isinstance(data, dict):
        model = data["model"]
        scaler = data.get("scaler")
    else:
        model = data
        scaler = None

    if use_df and feature_cols:
        input_df = pd.DataFrame([features], columns=feature_cols)
        if scaler and numerical_cols:
            input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
        pred = model.predict(input_df)
        try:
            proba = model.predict_proba(input_df)[0].tolist()
        except Exception:
            proba = None
    else:
        inp = [features]
        if scaler is not None:
            inp = scaler.transform(inp)
        pred = model.predict(inp)
        try:
            proba = model.predict_proba(inp)[0].tolist()
        except Exception:
            proba = None

    return {"prediction": int(pred[0]), "probabilities": proba}


# ---------------------------------------------------------------------------
# LLM Helpers
# ---------------------------------------------------------------------------
def _clean_llm(raw):
    c = raw.strip()
    if c.startswith("```json"):
        c = c[7:]
    if c.startswith("```"):
        c = c[3:]
    if c.endswith("```"):
        c = c[:-3]
    return c.strip()


def _call_llm(system_msg, user_msg, max_tokens=2048, temperature=0.2):
    if client is None:
        return None
    try:
        completion = client.chat.completions.create(
            model="meta/llama-3.3-70b-instruct",
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=temperature,
            top_p=0.7,
            max_tokens=max_tokens,
            stream=True,
        )
        full = ""
        for chunk in completion:
            if chunk.choices[0].delta.content is not None:
                full += chunk.choices[0].delta.content
        return json.loads(_clean_llm(full))
    except Exception as e:
        print(f"LLM error: {e}")
        return None


# ============================= API ROUTES ==================================

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": len(loaded_models), "models_failed": len(failed_models)})


# ---------------------------------------------------------------------------
# Model Metrics
# ---------------------------------------------------------------------------
@app.route("/api/models/metrics", methods=["GET"])
def model_metrics():
    metrics = {}
    for name, data in loaded_models.items():
        if isinstance(data, dict):
            metrics[name] = {
                k: v for k, v in data.items()
                if k not in ("model", "scaler", "level_encoder", "label_encoder",
                             "gender_mapping", "smoking_mapping")
            }
            # Convert numpy types
            for k, v in metrics[name].items():
                if isinstance(v, (np.floating, np.integer)):
                    metrics[name][k] = float(v)
                elif isinstance(v, np.ndarray):
                    metrics[name][k] = v.tolist()
        else:
            metrics[name] = {"type": str(type(data).__name__)}
    return jsonify({"models": metrics, "failed": failed_models})


# ---------------------------------------------------------------------------
# Diabetes Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/diabetes", methods=["POST"])
def predict_diabetes():
    try:
        d = request.json
        dm = loaded_models.get("diabetes_model")
        if dm is None:
            return jsonify({"error": "Model not loaded"}), 500

        if isinstance(dm, dict):
            model = dm["model"]
            scaler = dm.get("scaler")
            gender_map = dm.get("gender_mapping", {"Female": 0, "Male": 1, "Other": 2})
            smoking_map = dm.get("smoking_mapping", {"No Info": 0, "current": 1, "ever": 2, "former": 3, "never": 4, "not current": 5})
        else:
            model, scaler = dm, None
            gender_map = {"Female": 0, "Male": 1}
            smoking_map = {"never": 0, "current": 1, "former": 2, "not current": 3, "ever": 4, "No Info": 5}

        gender_val = gender_map.get(d["gender"], 0)
        smoking_val = smoking_map.get(d["smoking_history"], 0)

        inp = [[gender_val, d["age"], d["hypertension"], d["heart_disease"],
                smoking_val, d["bmi"], d["hba1c"], d["blood_glucose"]]]

        if scaler:
            inp = scaler.transform(inp)

        pred = model.predict(inp)
        try:
            proba = model.predict_proba(inp)[0].tolist()
        except:
            proba = None

        return jsonify({"prediction": int(pred[0]), "probabilities": proba})
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


# ---------------------------------------------------------------------------
# Heart Disease Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/heart", methods=["POST"])
def predict_heart():
    try:
        d = request.json
        hm = loaded_models.get("heart_model")
        if hm is None:
            return jsonify({"error": "Model not loaded"}), 500

        if isinstance(hm, dict):
            model = hm["model"]
            scaler = hm.get("scaler")
        else:
            model, scaler = hm, None

        sex_enc = 1 if d["sex"] == "Male" else 0
        cp_map = {"Asymptomatic (ASY)": 0, "Atypical Angina (ATA)": 1, "Non-Anginal Pain (NAP)": 2, "Typical Angina (TA)": 3}
        cp_enc = cp_map.get(d["chest_pain_type"], 0)
        fbs_enc = 1 if d["fasting_bs"] == "Yes" else 0
        restecg_map = {"Normal": 1, "ST-T Abnormality (ST)": 2, "LV Hypertrophy (LVH)": 0}
        restecg_enc = restecg_map.get(d["resting_ecg"], 1)
        exang_enc = 1 if d["exercise_angina"] == "Yes" else 0
        slope_map = {"Upsloping (Up)": 2, "Flat": 1, "Downsloping (Down)": 0}
        slope_enc = slope_map.get(d["st_slope"], 1)

        inp = [[d["age"], sex_enc, cp_enc, d["resting_bp"], d["cholesterol"], fbs_enc,
                restecg_enc, d["max_hr"], exang_enc, d["oldpeak"], slope_enc]]

        if scaler:
            inp = scaler.transform(inp)

        pred = model.predict(inp)
        try:
            proba = model.predict_proba(inp)[0].tolist()
        except:
            proba = None

        return jsonify({"prediction": int(pred[0]), "probabilities": proba})
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


# ---------------------------------------------------------------------------
# Parkinson's Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/parkinsons", methods=["POST"])
def predict_parkinsons():
    try:
        d = request.json
        result = _predict_packaged("parkinsons_model", d["features"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Lung Cancer Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/lung-cancer", methods=["POST"])
def predict_lung_cancer():
    try:
        d = request.json
        data = loaded_models.get("lung_cancer_model")
        if not data or not isinstance(data, dict):
            return jsonify({"error": "Model not loaded"}), 500

        model = data["model"]
        scaler = data["scaler"]
        level_enc = data["level_encoder"]

        gender_enc = 0 if d["gender"] == 1 else 1
        inp = [d["age"], gender_enc, d["air_pollution"], d["alcohol_use"], d["dust_allergy"],
               d["occupational_hazards"], d["genetic_risk"], d["chronic_lung_disease"],
               d["balanced_diet"], d["obesity"], d["smoking"], d["passive_smoker"],
               d["chest_pain"], d["coughing_blood"], d["fatigue"], d["weight_loss"],
               d["shortness_breath"], d["wheezing"], d["swallowing_difficulty"],
               d["clubbing"], d["frequent_cold"], d["dry_cough"], d["snoring"]]

        scaled = scaler.transform([inp])
        pred = model.predict(scaled)
        proba = model.predict_proba(scaled)[0]
        classes = level_enc.classes_.tolist()
        class_probs = {classes[i]: float(proba[i]) for i in range(len(classes))}

        return jsonify({
            "predicted_class": level_enc.classes_[pred[0]],
            "class_probabilities": class_probs,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Breast Cancer Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/breast-cancer", methods=["POST"])
def predict_breast_cancer():
    try:
        d = request.json
        result = _predict_packaged("breast_cancer_model", d["features"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Liver Cancer Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/liver-cancer", methods=["POST"])
def predict_liver_cancer():
    try:
        d = request.json
        data = loaded_models.get("liver_cancer_model")
        if not data:
            return jsonify({"error": "Model not loaded"}), 500

        gender_enc = 0 if d["gender"] == "Female" else 1
        alcohol_map = {"Never": 0, "Occasional": 1, "Regular": 2}
        smoking_map = {"Current": 0, "Former": 1, "Never": 2}
        activity_map = {"High": 0, "Low": 1, "Moderate": 2}

        features = [d["age"], gender_enc, d["bmi"],
                     alcohol_map.get(d["alcohol_consumption"], 0),
                     smoking_map.get(d["smoking_status"], 2),
                     d["hepatitis_b"], d["hepatitis_c"],
                     d["liver_function_score"], d["alpha_fetoprotein"],
                     d["cirrhosis_history"], d["family_history"],
                     activity_map.get(d["physical_activity"], 2),
                     d["diabetes"]]

        feature_cols = data.get("feature_columns", [
            "age", "gender", "bmi", "alcohol_consumption", "smoking_status",
            "hepatitis_b", "hepatitis_c", "liver_function_score", "alpha_fetoprotein_level",
            "cirrhosis_history", "family_history_cancer", "physical_activity_level", "diabetes"])
        numerical_cols = data.get("numerical_columns", [
            "age", "bmi", "hepatitis_b", "hepatitis_c", "liver_function_score",
            "alpha_fetoprotein_level", "cirrhosis_history", "family_history_cancer", "diabetes"])

        result = _predict_packaged("liver_cancer_model", features, use_df=True,
                                   feature_cols=feature_cols, numerical_cols=numerical_cols)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Kidney Disease Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/kidney", methods=["POST"])
def predict_kidney():
    try:
        d = request.json
        result = _predict_packaged("kidney_disease_model", d["features"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Liver Disease Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/liver-disease", methods=["POST"])
def predict_liver_disease():
    try:
        d = request.json
        gender_num = 1 if d["gender"] == "Male" else 0
        features = [d["age"], gender_num, d["total_bilirubin"], d["direct_bilirubin"],
                     d["alkaline_phosphotase"], d["alamine_aminotransferase"],
                     d["aspartate_aminotransferase"], d["total_proteins"],
                     d["albumin"], d["ag_ratio"]]
        result = _predict_packaged("liver_disease_model", features)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# Hepatitis C Prediction
# ---------------------------------------------------------------------------
@app.route("/api/predict/hepatitis", methods=["POST"])
def predict_hepatitis():
    try:
        d = request.json
        data = loaded_models.get("hepatitis_c_model")
        if not data:
            return jsonify({"error": "Model not loaded"}), 500

        sex_enc = 0 if d["sex"] == "Female" else 1
        features = [d["age"], sex_enc, d["alb"], d["alp"], d["alt"], d["ast"],
                     d["bil"], d["che"], d["chol"], d["crea"], d["ggt"], d["prot"]]

        feature_cols = data.get("feature_columns", ["Age", "Sex", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"])
        numerical_cols = data.get("numerical_columns", ["Age", "ALB", "ALP", "ALT", "AST", "BIL", "CHE", "CHOL", "CREA", "GGT", "PROT"])

        result = _predict_packaged("hepatitis_c_model", features, use_df=True,
                                   feature_cols=feature_cols, numerical_cols=numerical_cols)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# General Disease Prediction (symptom-based)
# ---------------------------------------------------------------------------
@app.route("/api/predict/general", methods=["POST"])
def predict_general():
    try:
        d = request.json
        data = loaded_models.get("general_disease_model")
        if not data or not isinstance(data, dict):
            return jsonify({"error": "Model not loaded"}), 500

        model = data["model"]
        label_enc = data["label_encoder"]
        symptom_cols = data.get("symptom_columns", [])

        input_vector = np.zeros(len(symptom_cols))
        for symptom in d.get("symptoms", []):
            if symptom in symptom_cols:
                input_vector[symptom_cols.index(symptom)] = 1

        input_df = pd.DataFrame([input_vector], columns=symptom_cols)
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

        predicted_disease = label_enc.inverse_transform([pred])[0]
        confidence = float(proba[pred] * 100)

        top_3_idx = np.argsort(proba)[-3:][::-1]
        top_3 = [{"disease": label_enc.inverse_transform([i])[0], "probability": float(proba[i] * 100)} for i in top_3_idx]

        return jsonify({
            "predicted_disease": predicted_disease,
            "confidence": confidence,
            "top_predictions": top_3,
            "symptom_columns": symptom_cols,
            "diseases": data.get("diseases", []),
        })
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


# ---------------------------------------------------------------------------
# Generic prediction endpoint for simpler models
# ---------------------------------------------------------------------------
@app.route("/api/predict/<model_key>", methods=["POST"])
def predict_generic(model_key):
    """Generic fallback – accepts {features: [...]} and runs the packaged model."""
    try:
        d = request.json
        result = _predict_packaged(model_key, d["features"])
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# LLM Proxy Endpoints
# ---------------------------------------------------------------------------
@app.route("/api/llm/recommendations", methods=["POST"])
def llm_recommendations():
    if client is None:
        return jsonify({"error": "NVIDIA API key not configured"}), 503
    d = request.json
    disease = d.get("disease_name", "")
    severity = d.get("severity", "moderate")
    patient_info = d.get("patient_info", {})

    prompt = f"""You are a medical AI assistant. Based on the following information, provide structured health recommendations.

Disease: {disease}
Severity: {severity}
Patient Information: {json.dumps(patient_info)}

Please provide recommendations in the following JSON format:
{{
    "name": "Patient Name",
    "topic": "{disease} Management",
    "dietary_plan": {{
        "foods_to_eat": ["list of recommended foods"],
        "foods_to_avoid": ["list of foods to avoid"],
        "daily_calories": "e.g., 1800-2000 kcal",
        "daily_protein": "e.g., 60-80g",
        "daily_carbohydrates": "e.g., 200-250g",
        "daily_fats": "e.g., 50-70g",
        "daily_fiber": "e.g., 25-30g",
        "daily_sodium": "e.g., <2300mg",
        "daily_sugar": "e.g., <25g added sugar",
        "daily_cholesterol": "e.g., <300mg",
        "meal_plan": {{"breakfast": "", "lunch": "", "dinner": "", "snacks": ""}},
        "hydration": "specific water intake recommendation",
        "vitamins_minerals": {{"vitamins": {{}}, "minerals": {{}}, "supplements": []}},
        "meal_timing": {{"schedule": "", "tips": ""}},
        "portion_sizes": {{}}
    }},
    "medications": {{
        "prescription_required": [],
        "over_the_counter": [],
        "medication_details": [
            {{"name": "", "dosage": "", "frequency": "", "duration": "", "approximate_cost": "", "generic_alternatives": []}}
        ]
    }},
    "doctor_visitation": {{
        "urgency": "immediate/within 24 hours/within a week/routine",
        "specialist_type": "",
        "tests_recommended": [],
        "followup_schedule": ""
    }},
    "precautions": {{
        "lifestyle_changes": [],
        "activities_to_avoid": [],
        "warning_signs": [],
        "emergency_symptoms": []
    }},
    "exercise_recommendations": {{
        "recommended_exercises": [],
        "duration": "",
        "frequency": "",
        "intensity": ""
    }}
}}

CRITICAL: Return ONLY valid JSON."""

    result = _call_llm(
        "You are a medical AI assistant. Return only valid JSON.",
        prompt,
    )
    if result is None:
        return jsonify({"error": "LLM call failed"}), 500
    return jsonify(result)


@app.route("/api/llm/health-tips", methods=["POST"])
def llm_health_tips():
    if client is None:
        return jsonify({"error": "NVIDIA API key not configured"}), 503
    d = request.json
    disease = d.get("disease_name", "")
    severity = d.get("severity", "moderate")

    prompt = f"""You are a medical AI assistant. Provide comprehensive health tips for managing {disease} (severity: {severity}).

Return JSON:
{{
    "disease_name": "{disease}",
    "daily_management_tips": [],
    "prevention_tips": [],
    "warning_signs": [],
    "quick_reminders": [],
    "do_and_dont": {{"do": [], "dont": []}},
    "lifestyle_modifications": []
}}

CRITICAL: Return ONLY valid JSON."""

    result = _call_llm(
        "You are a medical AI assistant. Return only valid JSON.",
        prompt,
        max_tokens=1536,
        temperature=0.3,
    )
    if result is None:
        return jsonify({"error": "LLM call failed"}), 500
    return jsonify(result)


@app.route("/api/llm/general-tips", methods=["GET"])
def llm_general_tips():
    if client is None:
        return jsonify({"error": "NVIDIA API key not configured"}), 503

    prompt = """Provide comprehensive general health and wellness tips.

Return JSON:
{
    "nutrition": [],
    "physical_activity": [],
    "sleep_rest": [],
    "mental_health": [],
    "preventive_care": [],
    "lifestyle_habits": [],
    "hydration": [],
    "immune_health": []
}

CRITICAL: Return ONLY valid JSON."""

    result = _call_llm(
        "You are a medical AI assistant. Return only valid JSON.",
        prompt,
        temperature=0.3,
    )
    if result is None:
        return jsonify({"error": "LLM call failed"}), 500
    return jsonify(result)


# ============================= AUTH & PROFILE ROUTES =======================

@app.route("/api/auth/register", methods=["POST"])
def register():
    try:
        data = request.json
        if User.query.filter_by(username=data['username']).first():
            return jsonify({"error": "Username already exists"}), 400
        if User.query.filter_by(email=data['email']).first():
            return jsonify({"error": "Email already exists"}), 400
        
        new_user = User(username=data['username'], email=data['email'])
        new_user.set_password(data['password'])
        db.session.add(new_user)
        db.session.commit()
        
        # Create an empty profile for the new user
        profile = Profile(user_id=new_user.id)
        db.session.add(profile)
        db.session.commit()
        
        return jsonify({"message": "User registered successfully"}), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/auth/login", methods=["POST"])
def login():
    try:
        data = request.json
        user = User.query.filter_by(username=data['username']).first()
        if user and user.check_password(data['password']):
            access_token = create_access_token(identity=str(user.id))
            return jsonify({
                "access_token": access_token, 
                "username": user.username,
                "user_id": user.id
            }), 200
        return jsonify({"error": "Invalid username or password"}), 401
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/user/profile", methods=["GET", "PUT"])
@jwt_required()
def user_profile():
    user_id = int(get_jwt_identity())
    profile = Profile.query.filter_by(user_id=user_id).first()
    
    if request.method == "GET":
        if not profile:
            return jsonify({"error": "Profile not found"}), 404
        return jsonify({
            "full_name": profile.full_name,
            "age": profile.age,
            "gender": profile.gender,
            "height": profile.height,
            "weight": profile.weight,
            "blood_group": profile.blood_group,
            "medical_history": profile.get_medical_history()
        })
    
    elif request.method == "PUT":
        data = request.json
        profile.full_name = data.get("full_name", profile.full_name)
        profile.age = data.get("age", profile.age)
        profile.gender = data.get("gender", profile.gender)
        profile.height = data.get("height", profile.height)
        profile.weight = data.get("weight", profile.weight)
        profile.blood_group = data.get("blood_group", profile.blood_group)
        if "medical_history" in data:
            profile.set_medical_history(data["medical_history"])
        
        db.session.commit()
        return jsonify({"message": "Profile updated successfully"})

@app.route("/api/user/history", methods=["GET"])
@jwt_required()
def get_history():
    user_id = int(get_jwt_identity())
    history = Prediction.query.filter_by(user_id=user_id).order_by(Prediction.created_at.desc()).all()
    results = []
    for p in history:
        data = p.get_data()
        results.append({
            "id": p.id,
            "disease": p.disease,
            "created_at": p.created_at.isoformat(),
            "inputs": data["inputs"],
            "result": data["result"]
        })
    return jsonify(results)

@app.route("/api/user/history/save", methods=["POST"])
@jwt_required()
def save_history():
    try:
        user_id = int(get_jwt_identity())
        data = request.json
        success = save_prediction(user_id, data['disease'], data['inputs'], data['result'])
        if success:
            return jsonify({"message": "Prediction saved successfully"}), 201
        return jsonify({"error": "Failed to save prediction"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Helper to save prediction record
def save_prediction(user_id, disease, inputs, result):
    try:
        new_pred = Prediction(user_id=user_id, disease=disease)
        new_pred.set_data(inputs, result)
        db.session.add(new_pred)
        db.session.commit()
        return True
    except Exception as e:
        print(f"Error saving prediction: {e}")
        return False


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)
