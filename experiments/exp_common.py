"""Tiện ích dùng chung cho các thực nghiệm: đường dẫn, lưu hình/JSON, bộ đếm thời gian."""
import json, os, sys, time
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
HERE = Path(__file__).resolve().parent
FIG_DIR = Path(os.getenv("FIG_DIR", HERE.parent / "artifacts" / "figures" / "experiments"))
RES_DIR = HERE / "results"
DATA_DIR = HERE.parents[1] / "data" / "raw"
DIA_AGENT = HERE.parents[1] / "dia_agent"
sys.path.insert(0, str(DIA_AGENT))      # để import ml.data_loader, ml.common
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 100, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def save_fig(fig, name):
    """Lưu hình PNG dpi 150 vào thư mục figures của báo cáo."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print("saved figure", name)


def save_json(obj, name):
    (RES_DIR / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


class Timer:
    def __init__(self): self.t = time.time()
    def lap(self): return round(time.time() - self.t, 1)
