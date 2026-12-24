from src.llm.explanations import build_messages, evaluate_explanation

ALERT = {
    "location": {"latitude": 11.8},
    "risk_assessment": {"level": "High", "probability": 0.8},
    "key_trigger_conditions": {"terrain_slope_deg": 28, "3d_antecedent_rainfall_mm": 110},
}


def test_prompt_strategies_exclude_location():
    direct = build_messages(ALERT, "direct")
    grounded = build_messages(ALERT, "grounded")
    assert direct != grounded
    assert "latitude" not in grounded[1]["content"]


def test_evaluation_rejects_invented_values():
    output = {"level": "High", "probability": 0.8,
              "evidence": {"terrain_slope_deg": 28}, "summary": "Research summary."}
    assert evaluate_explanation(output, ALERT)["passed"]
    output["evidence"]["terrain_slope_deg"] = 99
    assert not evaluate_explanation(output, ALERT)["passed"]


def test_evaluation_rejects_changed_risk_and_empty_evidence():
    output = {"level": "Low", "probability": 0.1, "evidence": {}, "summary": ""}
    result = evaluate_explanation(output, ALERT)
    assert not result["passed"]
    assert not any(result["checks"].values())
