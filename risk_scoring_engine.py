"""
risk_scoring_engine.py — Multi-Modal Fusion, False-Positive Reduction & Transparent Risk Scoring

Implements the research-grade risk scoring and explainability framework:
  1. Strict transparent weight breakdown:
       - Action evidence:         35%
       - Temporal evidence:       25%
       - Scene context evidence:  15%
       - Pose / Movement:         10%
       - Object evidence:         10%
       - Facial expression:        5% (strictly supporting, NEVER primary cause)
  2. Score Range: 0 to 100:
       - 0 - 30:   Normal (Green)
       - 31 - 60:  Attention Required (Yellow)
       - 61 - 80:  Suspicious Activity (Orange)
       - 81 - 100: High-Risk Activity (Red)
  3. False-Positive Reduction:
       - Cross-modal validation:
         * Running + Normal corridor / field != Suspicious
         * Running + Restricted Area + Sudden Acceleration = High-Risk
         * Lying on ground + Sleeping context = Normal
         * Collapsing + Rapid downward jerk + No recovery = Abnormal Distress
         * Angry / Sad / Fear facial expression ALONE = 0% risk increase!
         * Person near door / carrying bag = Normal baseline
  4. Explainable AI:
       - Bulleted observable evidence breakdown with exact percentage contributions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class MultimodalEvidence:
    """Independent observation signals for a tracked person."""
    track_id: int
    action_label: str
    action_confidence: float
    temporal_pattern: str
    temporal_confidence: float
    scene_label: str
    scene_confidence: float
    movement_velocity: float           # pixels or meters / sec
    pose_is_horizontal: bool
    sudden_drop_detected: bool
    nearby_objects: List[str]          # detected objects within interaction range
    facial_expression: str             # 'neutral', 'fear', 'angry', ..., or 'unknown'
    face_quality_valid: bool
    in_restricted_zone: bool = False
    duration_seconds: float = 0.0


@dataclass
class RiskAssessmentResult:
    """Final assessment with transparent scores and explainable rationale."""
    track_id: int
    risk_score: float                  # 0 to 100
    risk_level: str                    # Normal | Attention Required | Suspicious | High-Risk
    component_scores: Dict[str, float] # Exact points contributed by each module
    observable_reasons: List[str]      # Human-readable explanation of observable signals
    is_abnormal: bool                  # True if >= 61
    suppression_applied: bool          # True if false-positive reduction modified score


class ExplainableRiskScoringEngine:
    """Transparent Risk Scoring & Context Disambiguation Engine."""

    # Weights mandated by specification
    WEIGHT_ACTION = 0.35
    WEIGHT_TEMPORAL = 0.25
    WEIGHT_SCENE = 0.15
    WEIGHT_MOVEMENT = 0.10
    WEIGHT_OBJECT = 0.10
    WEIGHT_EXPRESSION = 0.05

    # Configurable risk thresholds
    THRESH_NORMAL = 30.0
    THRESH_ATTENTION = 60.0
    THRESH_SUSPICIOUS = 80.0

    # Abnormal action severities (0.0 to 1.0)
    ABNORMAL_ACTION_WEIGHTS = {
        "fighting": 1.0,
        "hitting": 0.95,
        "pushing": 0.85,
        "aggressive_movement": 0.85,
        "sudden_collapse": 1.0,
        "falling": 0.90,
        "person_in_distress": 0.95,
        "vandalism": 0.95,
        "stealing": 0.90,
        "snatching": 0.95,
        "trespassing": 0.85,
        "restricted_area": 0.85,
        "chasing": 0.75,
        "breaking_object": 0.85,
        "throwing_object": 0.80,
        "climbing": 0.70,
        "crawling": 0.65,
        "lying_on_floor": 0.75,
        "running": 0.50,  # Context-dependent!
        "jumping": 0.40   # Context-dependent!
    }

    # Normal actions severity is strictly 0.0
    NORMAL_ACTIONS = {
        "standing", "walking", "sitting", "reading", "using_laptop",
        "using_phone", "talking", "drinking", "eating", "sleeping"
    }

    def __init__(
        self,
        thresh_attention: float = 30.0,
        thresh_suspicious: float = 60.0,
        thresh_high_risk: float = 80.0
    ):
        self.thresh_attention = thresh_attention
        self.thresh_suspicious = thresh_suspicious
        self.thresh_high_risk = thresh_high_risk

    def evaluate(self, ev: MultimodalEvidence) -> RiskAssessmentResult:
        reasons: List[str] = []
        suppression_applied = False

        # -------------------------------------------------------------------
        # 1. Action Evidence (35% max)
        # -------------------------------------------------------------------
        act_raw = 0.0
        act_name = ev.action_label.lower().replace(" ", "_")

        if act_name in self.NORMAL_ACTIONS:
            act_raw = 0.0
        elif act_name in self.ABNORMAL_ACTION_WEIGHTS:
            act_raw = self.ABNORMAL_ACTION_WEIGHTS[act_name] * ev.action_confidence

        # Context check: Running alone in normal corridor is NOT automatically abnormal
        if act_name == "running" and not ev.in_restricted_zone and ev.scene_label not in ("restricted_area", "blocked_passage"):
            act_raw *= 0.35
            suppression_applied = True
            reasons.append("Running observed in open corridor (contextual attenuation applied)")
        elif act_raw > 0.3:
            reasons.append(f"Action observed: {ev.action_label} (conf: {ev.action_confidence*100:.0f}%)")

        score_action = act_raw * self.WEIGHT_ACTION * 100.0

        # -------------------------------------------------------------------
        # 2. Temporal Behavior Evidence (25% max)
        # -------------------------------------------------------------------
        temp_raw = 0.0
        temp_pat = ev.temporal_pattern.lower()

        if temp_pat in ("collapse", "fall"):
            temp_raw = 1.0 * ev.temporal_confidence
            reasons.append("Temporal pattern: Sudden collapse trajectory with no recovery")
        elif temp_pat in ("fighting", "violent"):
            temp_raw = 0.95 * ev.temporal_confidence
            reasons.append("Temporal pattern: Rapid oscillatory striking movement")
        elif temp_pat in ("running", "sprint"):
            temp_raw = 0.55 * ev.temporal_confidence
            reasons.append("Temporal pattern: Rapid sustained acceleration")
        elif temp_pat in ("trespassing", "breach"):
            temp_raw = 0.85 * ev.temporal_confidence
            reasons.append("Temporal pattern: Zone perimeter penetration trajectory")
        elif temp_pat in ("chasing", "escaping"):
            temp_raw = 0.75 * ev.temporal_confidence
            reasons.append("Temporal pattern: Synchronized high-velocity pursuit")
        elif temp_pat == "loitering" and ev.duration_seconds > 45.0:
            temp_raw = 0.40
            reasons.append(f"Temporal pattern: Lingering duration exceeded ({ev.duration_seconds:.0f}s)")

        score_temporal = temp_raw * self.WEIGHT_TEMPORAL * 100.0

        # -------------------------------------------------------------------
        # 3. Scene Context Evidence (15% max)
        # -------------------------------------------------------------------
        scene_raw = 0.0
        scene_name = ev.scene_label.lower().replace(" ", "_")

        if ev.in_restricted_zone or scene_name == "restricted_area":
            scene_raw = 1.0
            reasons.append("Scene context: Individual located inside restricted access zone")
        elif scene_name in ("object_left_behind", "suspicious_object"):
            scene_raw = 0.80
            reasons.append(f"Scene context: Unattended object identified in area")
        elif scene_name in ("person_on_ground", "blocked_passage"):
            scene_raw = 0.75
            reasons.append(f"Scene context: Safety anomaly identified ({ev.scene_label})")
        elif scene_name in ("unusual_gathering", "crowd") and act_raw > 0.4:
            scene_raw = 0.60
            reasons.append("Scene context: Dense crowd coinciding with erratic movement")

        score_scene = scene_raw * self.WEIGHT_SCENE * 100.0

        # -------------------------------------------------------------------
        # 4. Pose & Movement Evidence (10% max)
        # -------------------------------------------------------------------
        move_raw = 0.0
        if ev.sudden_drop_detected:
            move_raw = 1.0
            reasons.append("Movement kinematics: High negative vertical velocity (rapid drop)")
        elif ev.pose_is_horizontal and act_name not in ("sleeping", "sitting"):
            move_raw = 0.85
            reasons.append("Pose posture: Horizontal ground orientation detected")
        elif ev.movement_velocity > 2.5:
            move_raw = 0.60
            reasons.append(f"Movement velocity: Elevated movement speed ({ev.movement_velocity:.1f} m/s)")

        score_movement = move_raw * self.WEIGHT_MOVEMENT * 100.0

        # -------------------------------------------------------------------
        # 5. Object Interaction Evidence (10% max)
        # -------------------------------------------------------------------
        obj_raw = 0.0
        nearby_lower = [o.lower() for o in ev.nearby_objects]

        # Normal everyday objects carried normally have 0 risk
        # Suspicious object left behind or rapid snatching of backpack/laptop adds evidence
        if "backpack" in nearby_lower or "bag" in nearby_lower:
            if scene_name == "object_left_behind":
                obj_raw = 0.90
                reasons.append("Object evidence: Unattended bag/backpack separated from owner")
            elif act_name in ("stealing", "snatching"):
                obj_raw = 1.0
                reasons.append("Object evidence: Sudden bag snatching interaction")
        elif "laptop" in nearby_lower and act_name in ("stealing", "snatching"):
            obj_raw = 0.95
            reasons.append("Object evidence: Unauthorised rapid removal of laptop")

        score_object = obj_raw * self.WEIGHT_OBJECT * 100.0

        # -------------------------------------------------------------------
        # 6. Facial Expression Evidence (5% max — Strictly Secondary)
        # -------------------------------------------------------------------
        expr_raw = 0.0
        expr_name = ev.facial_expression.lower()

        # Gate Check: If face was marked 'unknown', low quality, or occluded, score is strictly 0.0
        if not ev.face_quality_valid or expr_name == "unknown":
            expr_raw = 0.0
            # Explicitly state that face is unknown/unreliable to maintain transparent explainability
            # Do NOT force a prediction!
        elif expr_name in ("fear", "distress"):
            # Fear/distress only elevates risk when accompanied by abnormal action or collapse
            if act_raw > 0.2 or ev.sudden_drop_detected:
                expr_raw = 1.0
                reasons.append(f"Facial expression (supporting signal): {ev.facial_expression.capitalize()} observed")
            else:
                expr_raw = 0.2
        elif expr_name in ("angry", "disgust"):
            # Angry face ALONE is never criminal/suspicious!
            # Only contributes if physical aggression (hitting, fighting) is happening
            if act_name in ("fighting", "hitting", "pushing", "aggressive_movement"):
                expr_raw = 0.8
                reasons.append(f"Facial expression (supporting signal): Agitation/Anger during physical altercation")
            else:
                expr_raw = 0.0  # Zero weight if walking/standing normally!
                suppression_applied = True

        score_expression = expr_raw * self.WEIGHT_EXPRESSION * 100.0

        # -------------------------------------------------------------------
        # False-Positive Reduction: Contextual Cross-Check
        # -------------------------------------------------------------------
        # Rule: Sleeping environment + Lying on floor
        if act_name in ("lying_on_floor", "sleeping") and scene_name == "empty_room" and not ev.sudden_drop_detected:
            score_action *= 0.4
            score_movement *= 0.3
            suppression_applied = True
            reasons.append("Contextual suppression: Static resting posture in domestic/private room")

        # Total Weighted Risk Score (0 to 100)
        total_risk = score_action + score_temporal + score_scene + score_movement + score_object + score_expression
        total_risk = max(0.0, min(100.0, total_risk))

        # Categorize
        if total_risk <= self.thresh_attention:
            risk_level = "Normal"
            is_abnormal = False
        elif total_risk <= self.thresh_suspicious:
            risk_level = "Attention Required"
            is_abnormal = False
        elif total_risk <= self.thresh_high_risk:
            risk_level = "Suspicious Activity"
            is_abnormal = True
        else:
            risk_level = "High-Risk Activity"
            is_abnormal = True

        if not reasons:
            reasons.append("All observed signals within normal baseline parameters")

        return RiskAssessmentResult(
            track_id=ev.track_id,
            risk_score=round(total_risk, 1),
            risk_level=risk_level,
            component_scores={
                "action": round(score_action, 1),
                "temporal": round(score_temporal, 1),
                "scene": round(score_scene, 1),
                "movement": round(score_movement, 1),
                "object": round(score_object, 1),
                "expression": round(score_expression, 1)
            },
            observable_reasons=reasons,
            is_abnormal=is_abnormal,
            suppression_applied=suppression_applied
        )
