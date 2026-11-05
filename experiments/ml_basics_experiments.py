"""Chạy toàn bộ thực nghiệm Chương 2 (học máy cơ bản). Dùng: python ml_basics_experiments.py [pima|reg|cdc]"""
import sys
from exp_common import save_json, Timer


def main(which):
    t = Timer()
    if which in ("all", "pima"):
        from ml_pima_logreg import run_pima
        r = run_pima(); save_json(r, "c2_pima.json"); print(r["results"]["NumPy (tự cài)"], t.lap())
    if which in ("all", "reg"):
        from ml_regression import run_regression
        r = run_regression(); save_json(r, "c2_regression.json"); print(r, t.lap())
    if which in ("all", "cdc"):
        from ml_cdc_mlp import run_cdc
        r = run_cdc(); save_json(r, "c2_cdc.json"); print("cdc done", t.lap())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
