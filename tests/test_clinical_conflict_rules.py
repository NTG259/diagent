"""Conflict flags between the model prediction and rule-based clinical evidence."""
from app.agents.clinical_conflict_rules import conflict_flags
from app.agents.rule_agent import RuleAgent


def pred(p, thr=0.65, imputed=0):
    return {"probability": p, "threshold": thr, "imputed_features": ["x"] * imputed}


def rules(m, p):
    return {f["rule"] for f in conflict_flags(m, p)}


def test_low_risk_but_diabetic_labs():
    assert "low_risk_but_diabetic_labs" in rules({"glucose_fasting": 130}, pred(0.2))
    assert "low_risk_but_diabetic_labs" in rules({"hba1c": 6.7}, pred(0.3))


def test_high_risk_but_normal_labs():
    assert "high_risk_but_normal_labs" in rules({"glucose_fasting": 90, "hba1c": 5.2}, pred(0.9))
    assert "high_risk_but_normal_labs" not in rules({}, pred(0.9))  # no labs -> nothing to contradict
    assert "high_risk_but_normal_labs" not in rules({"glucose_fasting": 90, "hba1c": 6.0}, pred(0.9))


def test_near_threshold_is_uncertain():
    assert "near_threshold_uncertain" in rules({}, pred(0.62))
    assert "near_threshold_uncertain" not in rules({}, pred(0.4))


def test_many_imputed_features_flag_and_review_marker():
    flags = conflict_flags({}, pred(0.1, imputed=6))
    assert flags[0]["rule"] == "many_imputed_features" and flags[0]["needs_human_review"]


def test_consistent_case_has_no_flags():
    assert conflict_flags({"glucose_fasting": 150}, pred(0.9)) == []


def test_rule_agent_review_prediction_combines_threshold_and_conflict_flags():
    res, conflicts = RuleAgent().review_prediction("", {"glucose_fasting": 130}, pred(0.1))
    assert any(f["rule"] == "fpg_diabetes" for f in res.flags)
    assert conflicts[0]["rule"] == "low_risk_but_diabetic_labs"
