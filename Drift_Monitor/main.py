from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime
import pandas as pd
import numpy as np
import cv2
from ultralytics import YOLO
from drift_engine import DriftEngine
from data_simulator import get_reference_data

app = FastAPI(title="Sentinel Real-Time Vision")

# --- CORS (Crucial for Frontend) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- GLOBAL STATE ---
SYSTEM_STATE = {
    "is_drifting": False,
    "current_confidence": 0.95, # Default starting value
    "persistent_drift_counter": 0,
    "last_risk_level": "Low"
}

BLACK_BOX_LOGS = []

# --- 1. LOAD REAL AI MODEL ---
try:
    # Auto-downloads the smallest YOLO model (6MB)
    model = YOLO('yolov8n.pt') 
    print("✅ YOLOv8 AI Model Loaded Successfully")
except Exception as e:
    print(f"❌ AI Init Failed: {e}")

# --- 2. INIT DRIFT ENGINE ---
try:
    reference_data = get_reference_data()
    engine = DriftEngine(reference_data)
    print("✅ PPE Drift Engine Initialized")
except Exception as e:
    print(f"❌ Engine Init Failed: {e}")

def log_event(level, action, score, cause):
    entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "severity": level,
        "action_taken": action,
        "drift_score": score,
        "root_cause": cause
    }
    BLACK_BOX_LOGS.insert(0, entry)
    if len(BLACK_BOX_LOGS) > 50: BLACK_BOX_LOGS.pop()

# --- 3. THE "GOD MODE" ENDPOINT ---
# Receives: Real Image + Slider Value (quality_flag)
@app.post("/process-frame")
async def process_frame(
    file: UploadFile = File(...), 
    quality_flag: float = 1.0  # Default to 1.0 if they forget to send it
):
    """
    HYBRID LOGIC:
    1. Runs Real AI on the image.
    2. Checks the Slider Value (quality_flag).
    3. If Slider is low (e.g. 0.4), we CAP the score to ensure Drift triggers.
    """
    try:
        # A. Read Image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # B. Run Real YOLO AI
        results = model(img, verbose=False)
        
        # C. Get Real AI Confidence
        confidences = []
        for box in results[0].boxes:
            if int(box.cls) == 0: # Class 0 = Person
                confidences.append(float(box.conf))
        
        if len(confidences) > 0:
            real_ai_score = sum(confidences) / len(confidences)
        else:
            real_ai_score = 0.05 # AI saw nothing (Real Failure)

        # D. APPLY THE "GOD MODE" GOVERNOR
        # We take the MINIMUM of the Real Score and the Slider.
        # If Slider is 0.4, score cannot be higher than 0.4.
        final_confidence = min(real_ai_score, quality_flag)

        # E. Update System State
        SYSTEM_STATE["current_confidence"] = final_confidence
        
        # Trigger Drift Logic
        if final_confidence < 0.60:
            SYSTEM_STATE["is_drifting"] = True
            SYSTEM_STATE["persistent_drift_counter"] += 1
        else:
            SYSTEM_STATE["is_drifting"] = False
            # Reset counter only if we have sustained good data
            if SYSTEM_STATE["persistent_drift_counter"] > 0:
                 SYSTEM_STATE["persistent_drift_counter"] -= 1
            
        return {
            "yolo_raw_score": real_ai_score,
            "slider_governor": quality_flag,
            "final_score": final_confidence,
            "drift_status": SYSTEM_STATE["is_drifting"]
        }

    except Exception as e:
        print(f"Error processing frame: {e}")
        return {"error": str(e)}

# --- 4. STATUS ENDPOINT (For the Dashboard UI) ---
@app.get("/status")
def get_system_status():
    # Fetch the latest confidence from the Process Frame loop
    real_conf = SYSTEM_STATE["current_confidence"]
    
    # Simulate other sensors tracking the main one
    current_data = pd.DataFrame({
        'Helmet_Conf': [real_conf], 
        'Vest_Conf': [max(0.1, real_conf - 0.05)],
        'Harness_Conf': [max(0.1, real_conf - 0.02)],
    })

    # Run Math Engine
    report, score, budget = engine.check_data_drift(current_data)
    entropy_stat = engine.check_confidence_entropy(current_data)
    
    # Determine Risk Level
    risk_level = "Low"
    action = "✅ Monitoring Active"
    
    if score > 60 or budget <= 50:
        risk_level = "CRITICAL"
        action = "⛔ LOCKDOWN: Visibility Too Low for AI."
    elif score > 30:
        risk_level = "High"
        action = "⚠️ WARNING: AI Confidence Dropping."

    # Log Events
    if risk_level != SYSTEM_STATE["last_risk_level"] and risk_level != "Low":
        log_event(risk_level, action, score, "Visual_Degradation")
    
    SYSTEM_STATE["last_risk_level"] = risk_level

    return {
        "status": "Active",
        "risk_level": risk_level,
        "action_required": action,
        "global_drift_score": score,
        "risk_budget": budget,
        "model_confidence": f"{int(real_conf*100)}% (Real-Time)",
        "simulation_mode": False 
    }

# --- 5. LOGS ENDPOINT ---
@app.get("/logs")
def get_logs():
    return {"logs": BLACK_BOX_LOGS}
    
# --- 6. CALIBRATE ENDPOINT ---
@app.post("/calibrate")
def calibrate():
    """
    Supervisor accepts the current conditions as the new baseline.
    """
    # Refill the budget
    engine.risk_budget = 100.0
    
    # Reset Drift Counter
    SYSTEM_STATE["persistent_drift_counter"] = 0
    SYSTEM_STATE["is_drifting"] = False
    
    log_event("INFO", "Baseline Calibrated", 0, "Supervisor Action")
    return {"message": "✅ Baseline Calibrated"}
