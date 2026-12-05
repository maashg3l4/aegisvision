import streamlit as st
import cv2
import numpy as np
from PIL import Image
import json
import urllib.request
import os
import sys
import torch
from ultralytics import YOLO
from groq import Groq

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.report_assistant.generator import generate_report, load_knowledge_base
from src.flywheel.manager import FlywheelManager
from src.policy.routing import route_inspection, InspectionResult
from src.policy.thresholds import *

# --- GLOBAL CONSTANTS ---
CLASS_NAMES = [
    'crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches',
    'punching_hole', 'welding_line', 'crescent_gap', 'water_spot', 'oil_spot',
    'silk_spot', 'rolled_pit', 'crease', 'waist_folding', 'dents', 'macular'
]

# --- CUSTOM CSS ---
st.markdown("""
<style>
    @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    .stApp { background-color: #0e1117; }
    h1 { font-family: 'Inter', sans-serif; font-weight: 700; letter-spacing: -1px; }
    .report-card { background: rgba(30, 41, 59, 0.7); backdrop-filter: blur(10px); border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 12px; padding: 24px; margin-top: 20px; animation: fadeIn 0.6s ease-out; box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3); }
    .report-title { color: #60a5fa; font-size: 14px; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 12px; }
    .report-text { color: #e2e8f0; font-size: 15px; line-height: 1.6; }
    .action-item { color: #f87171; font-weight: 600; margin-top: 10px; display: block; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL & OOD STATS ---
@st.cache_resource
def load_models():
    model_path = "/tmp/best.pt"
    model_url = "https://github.com/maashg3l4/aegisvision/releases/download/v4.2.1/best.pt"
    if not os.path.exists(model_path): 
        urllib.request.urlretrieve(model_url, model_path)
    
    ood_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src", "policy", "ood_stats.json")
    try:
        with open(ood_path, "r") as f:
            ood_stats = json.load(f)
    except Exception:
        ood_stats = None
        
    return YOLO(model_path), ood_stats

model, OOD_STATS = load_models()

def get_feature_embedding(img_bgr):
    embeddings = model.embed(img_bgr, embed=[10]) 
    return embeddings[0].cpu().numpy().flatten()

def _detection_only(raw, min_conf=0.25):
    dets = sorted([{"cls": int(b.cls[0]), "conf": float(b.conf[0]), "xyxy": [float(v) for v in b.xyxy[0]]} for b in raw.boxes], key=lambda d: d["conf"], reverse=True)
    top = dets[0] if dets and dets[0]["conf"] >= min_conf else None
    return InspectionResult(
        decision=DECISION_HUMAN_REVIEW,
        reason_codes=["OOD_GATE_UNAVAILABLE", "DEFECT_SUGGESTED" if top else "NO_DEFECT_EVIDENCE_ADVISORY"],
        top_class=CLASS_NAMES[top["cls"]] if top else "none",
        top_conf=top["conf"] if top else 0.0,
        boxes_to_draw=dets[:4] if top else [],
        is_ood=False, ood_score=0.0)

kb = load_knowledge_base()
try:
    fm = FlywheelManager()
    flywheel_available = True
except Exception:
    flywheel_available = False

if 'messages' not in st.session_state: st.session_state.messages = []
if 'inspection_results' not in st.session_state: st.session_state.inspection_results = None

# --- UI ---
st.title('AegisVision: Defect Inspection Assistant')
groq_key = st.secrets.get('GROQ_API_KEY', '')
if not groq_key:
    with st.sidebar:
        st.header('Configuration')
        st.text_input('Groq API Key:', type='password', key='groq_api_key')
    groq_key = st.session_state.get('groq_api_key', '')

uploaded_file = st.file_uploader('', type=['jpg', 'jpeg', 'png'])

if st.button('Run Inspection', use_container_width=True) and uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    
    with st.spinner('Analyzing...'):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        is_color_ood = np.mean(hsv[:, :, 1]) > SATURATION_THRESHOLD
        
        raw_results = model(img_bgr, conf=0.001, agnostic_nms=False, verbose=False)[0]
        feature_distance, gate_err = None, None
        
        if OOD_STATS is not None and "mean" in OOD_STATS:
            try:
                emb = get_feature_embedding(img_bgr)
                mean = np.asarray(OOD_STATS["mean"], dtype=np.float32)
                if emb.shape == mean.shape:
                    feature_distance = float(np.linalg.norm(emb - mean))
                    st.sidebar.caption(f"Feature distance: {feature_distance:.2f} (threshold {FEATURE_DISTANCE_THRESHOLD})")
                else:
                    gate_err = f"Shape mismatch: {emb.shape} vs {mean.shape}"
            except Exception as e:
                gate_err = str(e)
        else:
            gate_err = "Missing 'mean' key in ood_stats.json"

        if feature_distance is not None:
            res = route_inspection(
                raw_results=raw_results, 
                is_color_ood=is_color_ood, 
                feature_distance=feature_distance, 
                class_names=CLASS_NAMES
            )
        else:
            if gate_err:
                st.sidebar.warning(f"OOD gate offline: {gate_err}")
            res = _detection_only(raw_results)
        
        annotated_bgr = img_bgr.copy()
        if not res.is_ood:
            for box in res.boxes_to_draw:
                conf = box["conf"]
                x1, y1, x2, y2 = map(int, box["xyxy"])
                color = (0, 165, 255) if res.decision == DECISION_HUMAN_REVIEW else (0, 255, 0)
                label = f"{CLASS_NAMES[box['cls']]} {conf:.2f}"
                label_y = max(y1 - 10, 15)
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_bgr, (x1, label_y - h - 5), (x1 + w, label_y + 5), color, -1)
                cv2.putText(annotated_bgr, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, 2)
                
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        st.session_state.inspection_results = {
            'image': image, 'res': res, 'annotated_rgb': annotated_rgb
        }
        st.session_state.messages = []

# --- RENDER RESULTS ---
if st.session_state.inspection_results is not None:
    data = st.session_state.inspection_results
    res = data['res']
    
    col1, col2 = st.columns(2)
    with col1: st.image(data['image'], caption='Original Upload', use_column_width=True)
    with col2: 
        caption = "No defect localized. Image flagged as unfamiliar." if res.is_ood else "Detections (Orange = Review, Green = Reject)"
        st.image(data['annotated_rgb'], caption=caption, use_column_width=True)

    st.markdown('---')
    reasons_str = ", ".join(res.reason_codes)
    
    if res.decision == DECISION_REJECT:
        st.error(f"REJECTED: Confident defect detected ({res.top_class} at {res.top_conf:.2f}).")
    else:
        if res.reason_codes == ["OOD_GATE_UNAVAILABLE"]:
            st.warning("HUMAN REVIEW REQUIRED: OOD Gate is offline. Cannot verify image.")
        elif res.is_ood:
            st.error(f"UNFAMILIAR IMAGE: Out-of-Distribution detected (Dist: {res.ood_score:.2f}). Manual inspection required.")
        elif res.reason_codes == ["NO_DEFECT_EVIDENCE_ADVISORY"]:
            st.info("NO DEFECT DETECTED (ADVISORY): Model found no evidence, but human sign-off is required.")
        else:
            st.warning(f"HUMAN REVIEW REQUIRED: {reasons_str}")

    if not res.is_ood and res.top_class != 'none':
        try:
            report_text = generate_report(res.top_class, res.top_conf, res.decision, res.reason_codes, kb)
            lines = report_text.strip().split('\n')
            html = "<div class='report-card'><div class='report-title'>Aegis Report Assistant</div><div class='report-text'>"
            for line in lines:
                if 'RECOMMENDED ACTION' in line or 'Inspect' in line: html += f"<span class='action-item'>{line.strip()}</span>"
                elif '===' in line: continue
                else: html += f"{line.strip()}<br>"
            html += '</div></div>'
            st.markdown(html, unsafe_allow_html=True)
        except Exception as e: st.warning(f'Report Assistant error: {e}')

    # Feedback
    st.markdown('---')
    st.subheader('Inspector Feedback')
    temp_img_path = '/tmp/temp_upload.jpg'
    cv2.imwrite(temp_img_path, cv2.cvtColor(np.array(data['image']), cv2.COLOR_RGB2BGR))
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button('✅ Correct', use_container_width=True) and flywheel_available:
            try: fm.save_feedback(temp_img_path, res.top_class, res.top_conf, 0.0, 'CORRECT'); st.success('Saved!')
            except Exception as e: st.error(f"Error: {e}")
    with col2:
        if st.button('❌ False Positive', use_container_width=True) and flywheel_available:
            try: fm.save_feedback(temp_img_path, res.top_class, res.top_conf, 0.0, 'FALSE_POSITIVE'); st.success('Saved!')
            except Exception as e: st.error(f"Error: {e}")
    with col3:
        if st.button('⚠️ Missed Defect', use_container_width=True) and flywheel_available:
            try: fm.save_feedback(temp_img_path, res.top_class, res.top_conf, 0.0, 'MISSED_DEFECT'); st.success('Saved!')
            except Exception as e: st.error(f"Error: {e}")

    # Chat
    st.markdown('---')
    st.subheader('Ask Aegis')
    if not groq_key: st.info('Enter Groq API Key in sidebar.')
    else:
        for message in st.session_state.messages:
            with st.chat_message(message['role']): st.markdown(message['content'])
            
        user_question = st.chat_input('Ask about this inspection...')
        if user_question:
            st.session_state.messages.append({'role': 'user', 'content': user_question})
            with st.chat_message('user'): st.markdown(user_question)
            
            with st.chat_message('assistant'):
                with st.spinner('Thinking...'):
                    try:
                        client = Groq(api_key=groq_key)
                        sys_prompt = "You are AegisVision. Respond ONLY with a valid json object containing 'answer_text'. You must answer the user's question directly using the deterministic prefix provided. Do not ask for clarification unless the question is entirely unrelated to the inspection."
                        prefix = f"Decision: {res.decision}. Reasons: {reasons_str}.\n\n"
                        
                        res_json = json.loads(client.chat.completions.create(
                            messages=[{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': user_question}],
                            model='openai/gpt-oss-20b', temperature=0.0, response_format={'type': 'json_object'}
                        ).choices[0].message.content)
                        
                        final = prefix + res_json.get('answer_text', 'No answer.')
                        st.markdown(final)
                        st.session_state.messages.append({'role': 'assistant', 'content': final})
                    except Exception as e: st.error(f'Chat Error: {e}')
