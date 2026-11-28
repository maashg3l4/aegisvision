import streamlit as st
import cv2
import numpy as np
from PIL import Image
import json
import urllib.request
import os
import sys
from ultralytics import YOLO
from groq import Groq

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.report_assistant.generator import generate_report, load_knowledge_base
from src.flywheel.manager import FlywheelManager

# --- GLOBAL CONSTANTS ---
CLASS_NAMES = [
    'crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches',
    'punching_hole', 'welding_line', 'crescent_gap', 'water_spot', 'oil_spot',
    'silk_spot', 'rolled_pit', 'crease', 'waist_folding', 'dents', 'macular'
]
CRITICAL_CLASSES = ['crazing', 'rolled-in_scale', 'scratches', 'crease']
DECISION_ACCEPT = "ACCEPT"
DECISION_HUMAN_REVIEW = "HUMAN_REVIEW"
DECISION_REJECT = "REJECT"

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

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    model_url = "https://github.com/maashg3l4/aegisvision/releases/download/v4.2.1/best.pt"
    if not os.path.exists("/tmp/best.pt"): urllib.request.urlretrieve(model_url, "/tmp/best.pt")
    model = YOLO("/tmp/best.pt")
    return model

model = load_models()
kb = load_knowledge_base()
try:
    fm = FlywheelManager()
    flywheel_available = True
except Exception:
    flywheel_available = False

# --- SINGLE SOURCE OF TRUTH ---
def route_inspection(raw_results, is_ood):
    T_CLEAN, T_CONFIDENT = 0.25, 0.60
    IOU_AMBIG, AMBIG_MARGIN = 0.5, 0.15

    def _iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    if is_ood:
        return {"decision": DECISION_HUMAN_REVIEW, "reason_codes": ["OUT_OF_DOMAIN"], "top_class": "unknown", "top_conf": 0.0, "risk_score": None, "boxes_to_draw": []}

    dets = sorted([{"cls": int(b.cls[0]), "conf": float(b.conf[0]), "xyxy": [float(v) for v in b.xyxy[0]]} for b in raw_results.boxes], key=lambda d: d["conf"], reverse=True)
    top = dets[0] if dets else None

    if top is None or top["conf"] < T_CLEAN:
        return {"decision": DECISION_ACCEPT, "reason_codes": ["NO_DEFECT_EVIDENCE"], "top_class": "none", "top_conf": top["conf"] if top else 0.0, "risk_score": None, "boxes_to_draw": []}

    top_class = CLASS_NAMES[top["cls"]] if top["cls"] < len(CLASS_NAMES) else "unknown"
    reasons = []

    rivals = [d for d in dets[1:6] if d["cls"] != top["cls"] and d["conf"] >= T_CLEAN and top["conf"] - d["conf"] < AMBIG_MARGIN and _iou(top["xyxy"], d["xyxy"]) > IOU_AMBIG]
    if rivals: reasons.append("AMBIGUOUS_CLASS")
    if top_class in CRITICAL_CLASSES and top["conf"] < 0.85: reasons.append("CRITICAL_CLASS")
    if top["conf"] < T_CONFIDENT: reasons.append("LOW_CONFIDENCE")

    decision = DECISION_HUMAN_REVIEW if reasons else DECISION_REJECT
    return {"decision": decision, "reason_codes": reasons or ["DEFECT_CONFIRMED"], "top_class": top_class, "top_conf": top["conf"], "risk_score": None, "boxes_to_draw": [top] + rivals + [d for d in dets[1:] if d["conf"] >= T_CLEAN][:3]}

# --- STATE MANAGEMENT ---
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
        is_color_ood = np.mean(hsv[:, :, 1]) > 30
        
        raw_results = model(img_bgr, conf=0.001, agnostic_nms=False, verbose=False)[0]
        
        route = route_inspection(raw_results, is_color_ood)
        
        annotated_bgr = img_bgr.copy()
        if not is_color_ood:
            for box in route["boxes_to_draw"]:
                conf = box["conf"]
                x1, y1, x2, y2 = map(int, box["xyxy"])
                color = (0, 165, 255) if conf < 0.60 else (0, 255, 0)
                label = f"{CLASS_NAMES[box['cls']]} {conf:.2f}"
                label_y = max(y1 - 10, 15)
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(annotated_bgr, (x1, label_y - h - 5), (x1 + w, label_y + 5), color, -1)
                cv2.putText(annotated_bgr, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, 2)
                
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        st.session_state.inspection_results = {
            'image': image, 'results': raw_results, 'is_ood': bool(is_color_ood),
            'decision': route['decision'], 'reason_codes': route['reason_codes'],
            'top_class': route['top_class'], 'top_conf': route['top_conf'],
            'risk_score': route['risk_score'], 'annotated_rgb': annotated_rgb
        }
        st.session_state.messages = []

# --- RENDER RESULTS ---
if st.session_state.inspection_results is not None:
    res = st.session_state.inspection_results
    col1, col2 = st.columns(2)
    with col1: st.image(res['image'], caption='Original Upload', use_column_width=True)
    with col2: 
        caption = "No defect localized. Image flagged as unfamiliar." if res['is_ood'] else "Detections (Orange = Low Confidence)"
        st.image(res['annotated_rgb'], caption=caption, use_column_width=True)

    st.markdown('---')
    reasons_str = ", ".join(res['reason_codes'])
    
    if res['decision'] == DECISION_HUMAN_REVIEW:
        st.warning(f"HUMAN REVIEW REQUIRED: {reasons_str}")
    elif res['decision'] == DECISION_REJECT:
        st.error(f"REJECTED: Confident defect detected ({res['top_class']} at {res['top_conf']:.2f}).")
    else:
        st.success(f"AUTO-ACCEPTED: No defect evidence.")

    # Report Assistant
    if not res['is_ood'] and res['top_class'] != 'none' and len(res['results'].boxes) > 0:
        try:
            report_text = generate_report(res['top_class'], res['top_conf'], 0.0, kb, res['decision'] == DECISION_HUMAN_REVIEW)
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
    cv2.imwrite(temp_img_path, cv2.cvtColor(np.array(res['image']), cv2.COLOR_RGB2BGR))
    
    col1, col2, col3 = st.columns(3)
    conf_val = float(res['results'].boxes.conf[0].item()) if len(res['results'].boxes) > 0 else 0.0
    with col1:
        if st.button('✅ Correct', use_container_width=True) and flywheel_available:
            try: fm.save_feedback(temp_img_path, res['top_class'], conf_val, 0.0, 'CORRECT'); st.success('Saved!')
            except Exception as e: st.error(f"Error: {e}")
    with col2:
        if st.button('❌ False Positive', use_container_width=True) and flywheel_available:
            try: fm.save_feedback(temp_img_path, res['top_class'], conf_val, 0.0, 'FALSE_POSITIVE'); st.success('Saved!')
            except Exception as e: st.error(f"Error: {e}")
    with col3:
        if st.button('⚠️ Missed Defect', use_container_width=True) and flywheel_available:
            try: fm.save_feedback(temp_img_path, res['top_class'], conf_val, 0.0, 'MISSED_DEFECT'); st.success('Saved!')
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
                        prefix = f"Decision: {res['decision']}. Reasons: {reasons_str}. Risk Score: N/A.\n\n"
                        res_json = json.loads(client.chat.completions.create(
                            messages=[{'role': 'system', 'content': 'You are AegisVision.'}, {'role': 'user', 'content': user_question}],
                            model='openai/gpt-oss-20b', temperature=0.0, response_format={'type': 'json_object'}
                        ).choices[0].message.content)
                        
                        final = prefix + res_json.get('answer_text', 'No answer.')
                        st.markdown(final)
                        st.session_state.messages.append({'role': 'assistant', 'content': final})
                    except Exception as e: st.error(f'Chat Error: {e}')
