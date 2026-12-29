"""원자료 사이클 곡선 그림: python scripts/make_cycle_plot.py [zip 경로] → figures/04_cycle_curves.png
다른 부품이 모두 정상인 사이클만 골라 평균 곡선을 그린다(밸브 지연이 어느 시점에 나타나는지 보기 위함)."""
import io
import sys
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sensanom import data

ROOT = Path(__file__).resolve().parent.parent
zp = Path(sys.argv[1]) if len(sys.argv) > 1 else data.download(ROOT / "work" / "hydraulic.zip")
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": .3, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
z = zipfile.ZipFile(zp)
prof = np.loadtxt(io.StringIO(z.read("profile.txt").decode("latin-1")), dtype=int)
load = lambda s: np.loadtxt(io.StringIO(z.read(f"{s}.txt").decode("latin-1")))
cool, valve, pump, acc = prof[:, 0], prof[:, 1], prof[:, 2], prof[:, 3]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ts1 = load("TS1"); base = (valve == 100) & (pump == 0) & (acc == 130)
for lv, c in ((100, "#13314D"), (20, "#E8A317"), (3, "#B5402F")):
    ax[0].plot(np.arange(ts1.shape[1]), ts1[base & (cool == lv)].mean(0), color=c, label=f"cooler {lv} %")
ax[0].set(xlabel="time in cycle [s]", ylabel="TS1 temperature [°C]", title="Cooler: whole-cycle temperature shift"); ax[0].legend(fontsize=8)
base = (cool == 100) & (pump == 0) & (acc == 130)
t = np.arange(6000) / 100
for k, (s, ylab) in enumerate((("PS2", "PS2 pressure [bar]"), ("EPS1", "EPS1 motor power [W]"))):
    m = load(s)
    for lv, c in ((100, "#13314D"), (90, "#4C7A9B"), (80, "#E8A317"), (73, "#B5402F")):
        ax[k + 1].plot(t, m[base & (valve == lv)].mean(0), color=c, label=f"valve {lv} %")
    ax[k + 1].set(xlim=(8, 12), xlabel="time in cycle [s]", ylabel=ylab, title=f"Valve: {s}, 8-12 s (local transient)")
    ax[k + 1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "figures" / "04_cycle_curves.png"); plt.close(fig)
