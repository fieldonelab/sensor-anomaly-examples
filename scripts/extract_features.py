"""원자료(76 MB)를 내려받아 data/hydraulic_features.csv 로 줄인다: python scripts/extract_features.py [이미 받은 zip 경로]"""
import sys
from pathlib import Path
from sensanom import data

ROOT = Path(__file__).resolve().parent.parent
zp = Path(sys.argv[1]) if len(sys.argv) > 1 else data.download(ROOT / "work" / "hydraulic.zip")
prof, feats = data.extract(zp)
data.save_csv(ROOT / "data" / "hydraulic_features.csv", prof, feats)
print(prof.shape, feats.shape)
