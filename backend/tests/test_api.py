import math
import shutil

import pytest


def test_health_reports_files(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models"] == ["central", "fedavg"]
    assert body["files"]["quick_grid"] is True
    assert all(body["files"]["results"].values())


def test_fleet_counts_and_thresholds(client):
    r = client.get("/api/fleet", params={"critical": 30, "warning": 60})
    assert r.status_code == 200
    body = r.json()
    s = body["summary"]
    assert s["engines"] == 100 == len(body["engines"])
    assert s["critical"] + s["warning"] + s["ok"] == 100
    for e in body["engines"]:
        expected = "critical" if e["predicted_rul"] <= 30 else ("warning" if e["predicted_rul"] <= 60 else "ok")
        assert e["status"] == expected
    assert s["rmse"] > 0


def test_fleet_warning_is_forced_above_critical(client):
    body = client.get("/api/fleet", params={"critical": 50, "warning": 10}).json()
    assert body["thresholds"] == {"critical": 50, "warning": 51}


def test_fleet_model_switch_and_unknown_model(client):
    assert client.get("/api/fleet", params={"model": "fedavg"}).json()["model"] == "fedavg"
    r = client.get("/api/fleet", params={"model": "nope"})
    assert r.status_code == 503 and r.json()["code"] == "data_not_available"


def test_fleet_validation(client):
    assert client.get("/api/fleet", params={"critical": 0}).status_code == 422


def test_engine_detail(client):
    r = client.get("/api/engine/5")
    assert r.status_code == 200
    body = r.json()
    assert body["engine"]["engine"] == 5
    assert len(body["window"]) == 30 == len(body["steps"])
    assert len(body["window"][0]) == len(body["features"]) == 15
    assert body["steps"][-1] == 0
    assert client.get("/api/engine/0").status_code == 404
    assert client.get("/api/engine/101").status_code == 404


def test_predict_meta(client):
    body = client.get("/api/predict/meta").json()
    assert body["meta"]["cycle_max"] == 313
    assert len(body["sample"]["cycle"]) == 300
    assert body["gru_rmse"] == 13.28
    assert body["defaults"]["flights"] == int(206 * 0.6)


def test_predict_is_monotonic_and_ordered(client):
    def call(flights, temp, unit="C"):
        return client.post("/api/predict", json={"flights": flights, "hours": flights * 2.0,
                                                  "temperature": temp, "unit": unit}).json()
    young, old = call(60, 505), call(240, 505)
    hot = call(120, 525)
    cool = call(120, 500)
    assert old["estimate"]["remaining_flights"]["mid"] <= young["estimate"]["remaining_flights"]["mid"]
    assert hot["estimate"]["remaining_flights"]["mid"] <= cool["estimate"]["remaining_flights"]["mid"]
    rf = young["estimate"]["remaining_flights"]
    assert rf["low"] <= rf["mid"] <= rf["high"]
    assert young["estimate"]["hours_per_flight"] == pytest.approx(2.0)
    assert young["estimate"]["remaining_hours"]["mid"] == pytest.approx(rf["mid"] * 2.0)
    assert len(young["curves"]["temperature"]["x"]) == 60 and len(young["curves"]["flights"]["x"]) == 80


def test_predict_fahrenheit_matches_celsius(client):
    c = client.post("/api/predict", json={"flights": 150, "hours": 300, "temperature": 510, "unit": "C"}).json()
    f = client.post("/api/predict", json={"flights": 150, "hours": 300, "temperature": 950, "unit": "F"}).json()
    assert f["inputs"]["temperature_c"] == pytest.approx(510.0)
    assert f["estimate"]["remaining_flights"]["mid"] == pytest.approx(c["estimate"]["remaining_flights"]["mid"])


def test_predict_flags_out_of_range_inputs(client):
    body = client.post("/api/predict", json={"flights": 900, "hours": 1800, "temperature": 700, "unit": "C"}).json()
    codes = {i["code"] for i in body["issues"]}
    assert codes == {"flights_above_range", "temperature_out_of_range"}
    assert body["estimate"]["remaining_flights"]["mid"] >= 0


def test_predict_validation(client):
    assert client.post("/api/predict", json={"flights": 0, "hours": 10, "temperature": 500}).status_code == 422
    assert client.post("/api/predict", json={"flights": 10, "hours": 10, "temperature": 500, "unit": "K"}).status_code == 422


def test_federated_results(client):
    body = client.get("/api/federated/results").json()
    assert body["centralized"]["test_rmse"] == 13.28
    assert body["local"]["mean_test_rmse"] == 18.0 and len(body["local"]["clients"]) == 5
    assert len(body["fedavg"]["history"]["round"]) == 30
    labels = {(p["alpha"], p["label"]) for p in body["fedprox"]}
    assert (0.1, "FedAvg") in labels and (5.0, "FedProx (μ=0.1)") in labels


def test_security_results(client):
    body = client.get("/api/security/results").json()
    assert body["attacks"] == ["label_poison", "sign_flip"]
    assert body["defenses"] == ["fedavg", "median", "trimmed_mean", "krum"]
    assert {r["malicious_pct"] for r in body["rows"]} == {0, 10, 20, 30}


def test_privacy_results_handles_infinite_epsilon(client):
    body = client.get("/api/privacy/results").json()
    clip = next(r for r in body["dp"] if r["kind"] == "clip_only")
    assert clip["epsilon"] is None and clip["epsilon_infinite"] is True       # JSON-safe, flagged
    assert next(r for r in body["dp"] if r["kind"] == "no_dp")["noise_multiplier"] is None
    assert len(body["compression"]) == 5 and len(body["scaling"]) == 6
    # whole payload must be strict JSON (no NaN / Infinity)
    import json
    json.loads(client.get("/api/privacy/results").text, parse_constant=lambda c: pytest.fail(c))


def test_missing_result_files_degrade_gracefully(client, project):
    shutil.rmtree(project / "results")
    from backend.services import data_service
    data_service.read_json.cache_clear()
    data_service.read_csv.cache_clear()
    assert client.get("/api/federated/results").json() == {"centralized": None, "local": None, "fedavg": None, "fedprox": None}
    assert client.get("/api/security/results").json()["available"] is False
    assert client.get("/api/privacy/results").json()["available"] == {"dp": False, "compression": False, "scaling": False}
    assert client.get("/api/health").json()["status"] == "ok"


def test_missing_data_gives_503_not_500(client, project):
    (project / "data" / "predictions.npz").unlink()
    (project / "models" / "quick_grid.npz").unlink()
    from backend.services import data_service, quick_service
    data_service.load_predictions.cache_clear()
    quick_service._load.cache_clear()
    assert client.get("/api/fleet").status_code == 503
    assert client.get("/api/predict/meta").status_code == 503
    assert client.post("/api/predict", json={"flights": 10, "hours": 20, "temperature": 500}).status_code == 503
