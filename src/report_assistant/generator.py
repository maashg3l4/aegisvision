"""AegisVision - Report Generator (RAG Foundation)."""
import json
import os

def load_knowledge_base(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(__file__), "knowledge_base.json")
    with open(path, "r") as f:
        return json.load(f)

def generate_report(defect_class, confidence, decision, reason_codes, kb):
    """
    Generates a structured inspection report.
    Reads directly from the routing engine's output.
    """
    info = kb.get(defect_class, None)
    
    if not info:
        return f"Unknown defect class: {defect_class}. Manual inspection required."

    reasons_str = ", ".join(reason_codes)
    
    report = f"""
    === AEGISVISION INSPECTION REPORT ===
    Defect Detected: {defect_class.capitalize() if defect_class != 'none' else 'None'}
    Model Confidence: {confidence:.2f}
    Routing Decision: {decision}
    Reason Codes: {reasons_str}

    --- SCIENTIFIC ANALYSIS ---
    Definition: {info['definition']}
    Likely Root Cause: {info['cause']}

    --- RECOMMENDED ACTION ---
    {info['action']}
    ====================================
    """
    return report
