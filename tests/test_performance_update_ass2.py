"""Tests for shifts loading, the traffic cache and team validation (Assignment 2).

Run: python -m pytest tests/test_assignment2_data.py -v
"""

import pytest

from src.data_loader import ScenarioDataError, load_scenario
from src.traffic_model import TrafficModel, forward_filter, predict
from src.validator import validate_plan
from tests.test_data_loader import make_valid_scenario, write_csv
from tests.test_traffic_model import PROBS
from tests.test_validator import entry, make


# ---------------------------------------------------------------- shifts loading
def write_shifts(directory, rows):
    write_csv(directory / "shifts.csv", ["responder_id", "shift_start", "shift_end"], rows)


def row(rid, start, end):
    return {"responder_id": rid, "shift_start": start, "shift_end": end}


def test_without_shifts_file_responders_have_no_roster(tmp_path):
    data = load_scenario(make_valid_scenario(tmp_path / "S"))
    assert "shifts" not in data.responders[0]          # legacy: always on duty


def test_touching_and_overlapping_shifts_are_merged(tmp_path):
    scenario = make_valid_scenario(tmp_path / "S")
    write_shifts(scenario, [row("R1", 100, 200), row("R1", 0, 100),
                            row("R1", 150, 250), row("R1", 400, 500)])
    assert load_scenario(scenario).responders[0]["shifts"] == [(0, 250), (400, 500)]


def test_responder_without_shift_rows_is_never_on_duty(tmp_path):
    scenario = make_valid_scenario(tmp_path / "S")
    write_shifts(scenario, [])
    assert load_scenario(scenario).responders[0]["shifts"] == []


def test_invalid_shift_is_rejected(tmp_path):
    scenario = make_valid_scenario(tmp_path / "S")
    write_shifts(scenario, [row("R9", 0, 10)])         # unknown responder
    with pytest.raises(ScenarioDataError, match="Invalid shift"):
        load_scenario(scenario)
    write_shifts(scenario, [row("R1", 10, 10)])        # empty interval
    with pytest.raises(ScenarioDataError, match="Invalid shift"):
        load_scenario(scenario)


# ---------------------------------------------------------------- traffic cache
def test_cached_multiplier_equals_direct_hmm_computation():
    history = ["High", "High", "Low", "Medium"]
    model = TrafficModel({("A", "B"): forward_filter(history, PROBS)}, PROBS)
    belief = forward_filter(history, PROBS)
    for horizon in (0, 59, 60, 600, 7200, 43200):      # out of order: tests the chain
        expected = predict(belief, int(round(horizon / 60)), PROBS)
        direct = sum(expected[s] * {"Low": 1.0, "Medium": 1.25, "High": 1.5}[s] for s in expected)
        assert model.expected_multiplier("A", "B", horizon) == pytest.approx(direct)
        assert model.expected_multiplier("A", "B", horizon) == model.expected_multiplier("A", "B", horizon)


def test_cache_does_not_mix_roads():
    model = TrafficModel({("A", "B"): forward_filter(["High"] * 5, PROBS),
                          ("B", "A"): forward_filter(["Low"] * 5, PROBS)}, PROBS)
    assert model.expected_multiplier("A", "B", 600) > model.expected_multiplier("B", "A", 600)
    assert model.get("A", "B", 600)["High"] > model.get("B", "A", 600)["High"]


# ---------------------------------------------------------------- team validation
def team_scenario():
    data, planner, roads = make()
    data.incidents.append({"incident_id": "I4", "location": "B", "timestamp": 0.0,
                           "deadline": 100.0, "required_capability": "Medical;Rescue",
                           "time_required": 10.0})
    return data, planner, roads


TEAM = [entry("R1", "I4", ["A", "B"], 0), entry("R2", "I4", ["C", "B"], 30)]


def test_valid_team_plan_passes():
    data, planner, roads = team_scenario()
    assert validate_plan(TEAM, data, planner, roads).ok


def test_team_missing_a_skill_is_rejected():
    data, planner, roads = team_scenario()
    report = validate_plan(TEAM[:1], data, planner, roads)
    assert any("team lacks required skills" in e for e in report.errors)


def test_assignment_outside_shift_is_rejected():
    data, planner, roads = team_scenario()
    data.responders[0]["shifts"] = [(0, 30)]           # the team works until 40 + 10 = 50 > 30
    data.responders[1]["shifts"] = [(0, 1000)]
    report = validate_plan(TEAM, data, planner, roads)
    assert any("outside shift" in e for e in report.errors)
    data.responders[0]["shifts"] = [(0, 1000)]
    assert validate_plan(TEAM, data, planner, roads).ok