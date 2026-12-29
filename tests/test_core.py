import io
import zipfile
from pathlib import Path
import numpy as np
import pytest
from sensanom import data, evaluate as ev
from sensanom.detectors import MahalanobisDetector, PCAMonitor, RobustZ

ROOT = Path(__file__).resolve().parent.parent


def brute_auroc(n, a):
    return np.mean([(x > y) + 0.5 * (x == y) for x in a for y in n])


def test_auroc_hand_cases():
    assert ev.auroc([1, 2, 3], [4, 5]) == 1.0
    assert ev.auroc([4, 5], [1, 2, 3]) == 0.0
    assert ev.auroc([1, 1], [1, 1, 1]) == 0.5
    assert ev.auroc([1, 2], [2, 3]) == pytest.approx((1 + 0.5 + 1 + 1) / 4)


def test_auroc_matches_brute_force_with_ties():
    rng = np.random.default_rng(0)
    n, a = rng.integers(0, 8, 40), rng.integers(2, 10, 30)
    assert ev.auroc(n, a) == pytest.approx(brute_auroc(n, a))


def _gauss(n, p, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(p, p))
    return rng.normal(size=(n, p)) @ A.T


def test_mahalanobis_detects_shift_and_train_mean_is_about_dimension():
    G = _gauss(2500, 8, 1)            # 같은 분포에서 학습 2000 + 시험 500
    X, Xt = G[:2000], G[2000:]
    det = MahalanobisDetector(ridge=1e-6).fit(X)
    assert det.score(X).mean() == pytest.approx(8, rel=0.05)
    Xa = Xt.copy(); Xa[:, 3] += 4 * Xt[:, 3].std()
    assert ev.auroc(det.score(Xt), det.score(Xa)) > 0.9


def test_pca_monitor_t2_mean_equals_retained_components_and_flags_off_subspace():
    rng = np.random.default_rng(3)
    L = rng.normal(size=(2000, 3)) @ rng.normal(size=(3, 10)) + 0.05 * rng.normal(size=(2000, 10))   # 3 개 잠재 변수
    det = PCAMonitor(var=0.99).fit(L)
    t2, _ = det.scores(L)
    assert t2.mean() == pytest.approx(det.k, rel=0.05)
    off = L[:200] + rng.normal(size=(200, 10)) * 1.0                      # 부분공간 밖 잡음
    assert ev.auroc(det.score(L[200:400]), det.score(off)) > 0.9


def test_constant_column_does_not_break_detectors():
    X = _gauss(300, 5, 4); X[:, 2] = 7.0
    for D in (MahalanobisDetector, PCAMonitor, RobustZ):
        s = D().fit(X).score(X)
        assert np.all(np.isfinite(s))


def test_group_split_is_disjoint_and_complete():
    labels = np.array([[c, v, 0, 130, 0] for c in (100, 20) for v in (100, 90, 80) for _ in range(5)])
    nm = ev.normal_mask(labels, "pump")           # 전부 정상
    tr, te = ev.group_split(labels, nm, seed=1)
    assert set(tr).isdisjoint(te) and len(tr) + len(te) == nm.sum()
    key = lambda i: tuple(labels[i, :4])
    assert {key(i) for i in tr}.isdisjoint({key(i) for i in te})
    tr2, _ = ev.group_split(labels, nm, seed=1)
    assert list(tr) == list(tr2)


def test_cycle_stats():
    m = np.array([[1.0, 2.0, 3.0], [4.0, 4.0, 4.0]])
    s = data.cycle_stats(m)
    assert s.shape == (2, 4) and np.allclose(s[0], [2.0, np.std([1, 2, 3]), 1.0, 3.0]) and np.allclose(s[1], [4, 0, 4, 4])


def test_extract_from_small_zip(tmp_path):
    zp = tmp_path / "x.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("profile.txt", "3\t100\t0\t130\t1\n100\t100\t0\t130\t0\n")
        for s in data.SENSORS:
            z.writestr(f"{s}.txt", "1\t2\t3\n4\t5\t6\n")
    prof, f = data.extract(zp)
    assert prof.shape == (2, 5) and f.shape == (2, 68)
    out = tmp_path / "f.csv"; data.save_csv(out, prof, f)
    p2, f2 = data.load_csv(out)
    assert (p2 == prof).all() and np.allclose(f2, f, rtol=1e-5)


def test_download_rejects_wrong_checksum(monkeypatch, tmp_path):
    class R(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: R(b"not the file"))
    with pytest.raises(ValueError):
        data.download(tmp_path / "h.zip")
    assert not (tmp_path / "h.zip").exists()
