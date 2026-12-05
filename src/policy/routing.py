"""
AegisVision - Routing Logic (Single Source of Truth)
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Any
from .thresholds import *

@dataclass
class InspectionResult:
    decision: str
    reason_codes: List[str]
    top_class: str
    top_conf: float
    boxes_to_draw: List[Dict]
    is_ood: bool
    ood_score: float

def _calculate_iou(boxA, boxB):
    # Determines overlap between two boxes
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return iou

def route_inspection(raw_results, is_color_ood, feature_distance, class_names):
    """
    Main routing function. Returns an InspectionResult object.
    """
    reasons = []
    
    # 1. OOD Gate (Color/Texture or Feature Distance)
    if is_color_ood or feature_distance > FEATURE_DISTANCE_THRESHOLD:
        return InspectionResult(
            decision=DECISION_HUMAN_REVIEW,
            reason_codes=["OUT_OF_DOMAIN"],
            top_class="unknown",
            top_conf=0.0,
            boxes_to_draw=[],
            is_ood=True,
            ood_score=feature_distance
        )

    # 2. No Detections (Advisory)
    if len(raw_results.boxes) == 0:
        return InspectionResult(
            decision=DECISION_HUMAN_REVIEW,
            reason_codes=["NO_DEFECT_EVIDENCE_ADVISORY"],
            top_class="none",
            top_conf=0.0,
            boxes_to_draw=[],
            is_ood=False,
            ood_score=feature_distance
        )

    # 3. Extract and sort boxes
    dets = sorted(
        [{"cls": int(b.cls[0]), "conf": float(b.conf[0]), "xyxy": [float(v) for v in b.xyxy[0]]} for b in raw_results.boxes],
        key=lambda d: d["conf"], reverse=True
    )
    
    top = dets[0]
    top_class = class_names[top["cls"]] if top["cls"] < len(class_names) else "unknown"
    top_conf = top["conf"]

    # 4. Ambiguity Gate
    rivals = []
    for d in dets[1:6]:
        if d["cls"] != top["cls"] and d["conf"] >= T_CLEAN:
            if (top["conf"] - d["conf"]) < AMBIG_MARGIN and _calculate_iou(top["xyxy"], d["xyxy"]) > IOU_AMBIG:
                rivals.append(d)
    if rivals:
        reasons.append("AMBIGUOUS_CLASS")

    # 5. Critical Class Gate
    if top_class in CRITICAL_CLASSES and top_conf < T_CRITICAL_CONF:
        reasons.append("CRITICAL_CLASS")

    # 6. Confidence Gate
    if top_conf < T_CONFIDENT:
        reasons.append("LOW_CONFIDENCE")

    # 7. Decision
    decision = DECISION_HUMAN_REVIEW if reasons else DECISION_REJECT
    if not reasons:
        reasons = ["DEFECT_CONFIRMED"]

    return InspectionResult(
        decision=decision,
        reason_codes=reasons,
        top_class=top_class,
        top_conf=top_conf,
        boxes_to_draw=([top] if top["conf"] >= T_CLEAN else []) + rivals + [d for d in dets[1:] if d["conf"] >= T_CLEAN][:3],
        is_ood=False,
        ood_score=feature_distance
    )
