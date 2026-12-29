"""UCI 「Condition monitoring of hydraulic systems」(Helwig·Pignanelli·Schütze, ZeMA gGmbH, CC BY 4.0,
DOI 10.24432/C5CW21)를 받아 사이클별 특징표로 줄인다.

원자료는 사이클(행)×시점(열)의 탭 구분 행렬이다. 센서 17 종(압력 6, 모터 전력, 유량 2, 온도 4, 진동, 냉각 효율·전력, 효율 계수).
특징: 센서마다 한 사이클(60 초)의 평균·표준편차·최솟값·최댓값 → 17×4 = 68 열.
"""
from __future__ import annotations
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path
import numpy as np

URL = "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip"
ZIP_SHA256 = "24128aad2ee45eea7e6b63ebbd9992cdf25d0483a2cebefbfc13bc69079af1f2"
SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"]
STATS = ("mean", "std", "min", "max")
LABELS = ["cooler", "valve", "pump", "accumulator", "stable"]
FEATURES = [f"{s}_{t}" for s in SENSORS for t in STATS]
NORMAL = {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}   # 각 부품의 정상 값(자료 설명 profile.txt)


def download(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=300) as r:
        raw = r.read()
    got = hashlib.sha256(raw).hexdigest()
    if got != ZIP_SHA256:
        raise ValueError(f"내려받은 파일의 sha256 이 기록과 다릅니다: {got}")
    dest.write_bytes(raw)
    return dest


def cycle_stats(mat: np.ndarray) -> np.ndarray:
    return np.stack([mat.mean(axis=1), mat.std(axis=1), mat.min(axis=1), mat.max(axis=1)], axis=1)


def extract(zip_path: Path):
    """zip 에서 (라벨 행렬 (n,5), 특징 행렬 (n,68))."""
    with zipfile.ZipFile(zip_path) as z:
        prof = np.loadtxt(io.StringIO(z.read("profile.txt").decode("latin-1")), dtype=int)
        cols = []
        for s in SENSORS:
            mat = np.loadtxt(io.StringIO(z.read(f"{s}.txt").decode("latin-1")), dtype=float)
            cols.append(cycle_stats(mat))
    return prof, np.concatenate(cols, axis=1)


def save_csv(path: Path, prof, feats):
    header = ",".join(["cycle"] + LABELS + FEATURES)
    rows = np.column_stack([np.arange(len(prof)), prof, feats])
    fmt = ["%d"] * 6 + ["%.6g"] * feats.shape[1]
    np.savetxt(path, rows, delimiter=",", header=header, comments="", fmt=fmt)


def load_csv(path: Path):
    with open(path, encoding="utf-8") as f:
        head = f.readline().strip().split(",")
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    assert head[1:6] == LABELS and head[6:] == FEATURES
    return arr[:, 1:6].astype(int), arr[:, 6:]
