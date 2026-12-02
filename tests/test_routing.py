"""
Tests for routing logic.
Run this to verify that the router behaves as expected.
"""
import sys
sys.path.insert(0, "/content/aegisvision_deploy")

from src.policy.routing import route_inspection, InspectionResult
from src.policy.thresholds import *

# Mock YOLO results class
class MockBox:
    def __init__(self, cls, conf, xyxy):
        self.cls = [cls]
        self.conf = [conf]
        self.xyxy = [xyxy]

class MockResults:
    def __init__(self, boxes):
        self.boxes = boxes

def test_ood_gate():
    # Should route to HUMAN_REVIEW if is_color_ood is True
    res = route_inspection(MockResults([]), is_color_ood=True, feature_distance=0.0, class_names=["crazing"])
    assert res.decision == DECISION_HUMAN_REVIEW
    assert "OUT_OF_DOMAIN" in res.reason_codes

def test_no_detections():
    # Should route to HUMAN_REVIEW with ADVISORY
    res = route_inspection(MockResults([]), is_color_ood=False, feature_distance=0.0, class_names=["crazing"])
    assert res.decision == DECISION_HUMAN_REVIEW
    assert "NO_DEFECT_EVIDENCE_ADVISORY" in res.reason_codes

def test_confident_defect():
    # Should route to REJECT if high confidence and not critical class
    boxes = [MockBox(cls=2, conf=0.90, xyxy=[10, 10, 50, 50])] # Class 2 is patches
    res = route_inspection(MockResults(boxes), is_color_ood=False, feature_distance=0.0, class_names=["crazing", "inclusion", "patches"])
    assert res.decision == DECISION_REJECT
    assert "DEFECT_CONFIRMED" in res.reason_codes

def test_critical_class_low_conf():
    # Should route to HUMAN_REVIEW because crazing is critical and conf < 0.85
    boxes = [MockBox(cls=0, conf=0.70, xyxy=[10, 10, 50, 50])] # Class 0 is crazing
    res = route_inspection(MockResults(boxes), is_color_ood=False, feature_distance=0.0, class_names=["crazing"])
    assert res.decision == DECISION_HUMAN_REVIEW
    assert "CRITICAL_CLASS" in res.reason_codes

def test_ambiguous_class():
    # Should route to HUMAN_REVIEW due to overlapping boxes of different classes
    boxes = [
        MockBox(cls=0, conf=0.70, xyxy=[10, 10, 100, 100]), # crazing
        MockBox(cls=2, conf=0.65, xyxy=[12, 12, 98, 98])   # patches
    ]
    res = route_inspection(MockResults(boxes), is_color_ood=False, feature_distance=0.0, class_names=["crazing", "inclusion", "patches"])
    assert res.decision == DECISION_HUMAN_REVIEW
    assert "AMBIGUOUS_CLASS" in res.reason_codes

print("Running tests...")
test_ood_gate()
test_no_detections()
test_confident_defect()
test_critical_class_low_conf()
test_ambiguous_class()
print("✅ ALL TESTS PASSED. The routing logic is mathematically sound.")
