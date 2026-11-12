"""Patient Data Agent: validation, normalisation and error reporting (no models needed)."""
import pytest

from app.agents.patient_data_agent import CDC_REQUIRED, PatientDataAgent

CDC_OK = {k: 0 for k in CDC_REQUIRED}
CDC_OK.update({"BMI": 27, "GenHlth": 3, "Age": 7, "Education": 4, "Income": 5, "Sex": 1})
PIMA_OK = {"Pregnancies": 2, "Glucose": 120, "BloodPressure": 70, "SkinThickness": 30, "Insulin": 100,
           "BMI": 30, "DiabetesPedigreeFunction": 0.5, "Age": 40}
agent = PatientDataAgent()


def test_valid_cdc_passes_and_age_years_become_brfss_category():
    feats = {k: v for k, v in CDC_OK.items() if k != "Age"} | {"AgeYears": 52}
    r = agent.process("cdc", feats)
    assert r["status"] == "ok" and r["features"]["Age"] == 7 and "AgeYears" not in r["features"]
    assert r["measurements"]["age"] == 52 and r["measurements"]["bmi"] == 27


def test_missing_required_cdc_fields_is_invalid_unless_allowed():
    r = agent.process("cdc", {"BMI": 30})
    assert r["status"] == "invalid" and "HighBP" in r["errors"][0]
    assert agent.process("cdc", {"BMI": 30}, allow_missing=True)["status"] == "ok"


@pytest.mark.parametrize("field,value", [("HighBP", 2), ("BMI", 5), ("GenHlth", 9), ("Education", 3.5), ("MentHlth", 31)])
def test_cdc_range_and_binary_errors(field, value):
    r = agent.process("cdc", {**CDC_OK, field: value})
    assert r["status"] == "invalid" and any(e.startswith(field) for e in r["errors"])


def test_non_numeric_and_nan_values_rejected():
    assert agent.process("cdc", {**CDC_OK, "BMI": float("nan")})["status"] == "invalid"
    assert agent.process("cdc", {**CDC_OK, "BMI": "30"})["status"] == "invalid"


def test_bmi_computed_from_height_and_weight():
    feats = {k: v for k, v in CDC_OK.items() if k != "BMI"} | {"height_cm": 170, "weight_kg": 80}
    r = agent.process("cdc", feats)
    assert r["status"] == "ok" and r["features"]["BMI"] == 27.7
    assert "height_cm" not in r["features"] and any("BMI được tính" in w for w in r["warnings"])


def test_height_without_weight_is_error():
    assert agent.process("cdc", {**CDC_OK, "height_cm": 170})["status"] == "invalid"


def test_mmol_to_mgdl_conversion():
    r = agent.process("cdc", CDC_OK, {"glucose_fasting": 7.0, "hba1c": 6.0}, glucose_unit="mmol/L")
    assert r["measurements"]["glucose_fasting"] == 126.0 and r["measurements"]["hba1c"] == 6.0
    p = agent.process("pima", {**PIMA_OK, "Glucose": 6.7}, glucose_unit="mmol/L")
    assert p["status"] == "ok" and p["features"]["Glucose"] == pytest.approx(120.6)


def test_mgdl_value_that_looks_like_mmol_warns():
    r = agent.process("cdc", CDC_OK, {"glucose_fasting": 6.5})
    assert any("mmol/L" in w for w in r["warnings"])


def test_pima_zero_means_missing():
    r = agent.process("pima", {**PIMA_OK, "Insulin": 0, "SkinThickness": 0})
    assert r["status"] == "ok" and "Insulin" not in r["features"] and "SkinThickness" not in r["features"]
    assert len([w for w in r["warnings"] if "thiếu" in w]) == 2
    assert r["measurements"]["glucose_ogtt"] == 120  # Pima glucose is the 2-h OGTT value


def test_pima_required_fields_and_unknown_dataset():
    assert agent.process("pima", {"Age": 40})["status"] == "invalid"
    assert agent.process("xyz", {})["status"] == "invalid"


def test_measurement_out_of_range_is_error():
    r = agent.process("cdc", CDC_OK, {"hba1c": 40})
    assert r["status"] == "invalid" and "hba1c" in r["errors"][0]
