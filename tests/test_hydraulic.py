"""저장소에 둔 특징표(data/hydraulic_features.csv)와 평가 결과에 대한 시험."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from sensanom import data, evaluate as ev
from sensanom.detectors import MahalanobisDetector, PCAMonitor

ROOT = Path(__file__).resolve().parent.parent
labels, X = data.load_csv(ROOT / "data" / "hydraulic_features.csv")


def test_table_matches_dataset_description():
    assert labels.shape == (2205, 5) and X.shape == (2205, 68) and np.isfinite(X).all()
    assert Counter(labels[:, 0]) == {100: 741, 20: 732, 3: 732}          # profile.txt 의 냉각기 상태 분포
    assert Counter(labels[:, 1]) == {100: 1125, 90: 360, 80: 360, 73: 360}
    healthy = (labels[:, :4] == [100, 100, 0, 130]).all(axis=1)
    assert healthy.sum() == 21                                           # 모든 부품이 정상인 사이클은 21 개뿐


def test_pipeline_is_deterministic():
    d = {"Mahalanobis": MahalanobisDetector}
    a = ev.run_component(X, labels, "pump", d, seeds=range(2))
    b = ev.run_component(X, labels, "pump", d, seeds=range(2))
    assert a == b


def test_cooler_is_easy_and_valve_is_not_with_summary_statistics():
    d = {"Mahalanobis": MahalanobisDetector, "PCA": PCAMonitor}
    cooler = ev.run_component(X, labels, "cooler", d, seeds=range(4))
    valve = ev.run_component(X, labels, "valve", d, seeds=range(4))
    assert np.mean(cooler["Mahalanobis"]["auroc"]) > 0.9
    assert np.mean(valve["Mahalanobis"]["auroc"]) < 0.65 and np.mean(valve["PCA"]["auroc"]) < 0.65


def test_recorded_summary_consistent_with_table():
    r = json.loads((ROOT / "results" / "eval.json").read_text())
    assert r["seeds"] == 20 and set(r["summary"]) == set(ev.COMPONENTS)
    for c in ev.COMPONENTS:
        for d, v in r["summary"][c].items():
            assert 0.0 <= v["auroc_mean"] <= 1.0 and 0.0 <= v["fpr_mean"] <= 1.0
    assert r["summary"]["cooler"]["Mahalanobis"]["auroc_mean"] > 0.9
