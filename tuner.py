# tuner.py
# Перебор конфигураций для main.py. Собирает метрики в CSV и печатает ТОП-5.

import os, json, itertools, subprocess, sys, time
from pathlib import Path
import pandas as pd

MAIN = "main.py"              # путь к main.py (если в другой папке — поправь)
OUT_ROOT = Path("out_tuning") # корень результатов
KX, KY = 3, 3                 # степени сплайна по умолчанию (перебор можно добавить)

# --- Сетка гиперпараметров (сузи при необходимости) ---
GRID = {
    "nx":    [24, 30, 36],            # можно добавить 42
    "ny":    [24, 30, 36],
    "lam":   [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "reg":   ["identity", "laplacian"],
    "knots": ["uniform", "quantile"],
    "rob":   [True, False],           # IRLS
    "dens":  [True, False],           # density weights
    # степени тоже можно перебирать: добавь списки и вложи в product
}

GRID_G   = 200        # grid для экспорта (больше = дольше)
VIZ      = False      # визу не считаем в тюнере — экономим время
DOWNSAMPLE = None     # например 0.5 — грубый прогон на половине точек
SEED = 42


def run_one(in_path: str, nx: int, ny: int, lam: float, reg: str, knots: str, robust: bool, dens: bool) -> dict:
    cfg = f"nx{nx}_ny{ny}_kx{KX}_ky{KY}_lam{lam:g}_reg{reg}_knots{knots}_rob{int(robust)}_dens{int(dens)}"
    out_dir = OUT_ROOT / cfg
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, MAIN,
           "--in", in_path,
           "--nx", str(nx), "--ny", str(ny),
           "--kx", str(KX), "--ky", str(KY),
           "--lambda", str(lam),
           "--reg", reg,
           "--knots", knots,
           "--grid", str(GRID_G),
           "--out_dir", str(out_dir),
           "--seed", str(SEED)
           ]
    if robust: cmd.append("--robust")
    if dens:   cmd.append("--density_weights")
    if VIZ:    cmd.append("--viz")
    if DOWNSAMPLE is not None:
        cmd += ["--downsample", str(DOWNSAMPLE)]

    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    dt = time.time() - t0
    log = proc.stdout

    # читаем метрики
    metrics_path = out_dir / "metrics.json"
    m = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            m = json.load(f)
    else:
        # fallback — парсинг лога
        for line in log.splitlines():
            for key in ["RMSE", "MAE", "R2", "MaxAbs"]:
                if line.strip().startswith(key + ":"):
                    try:
                        m[key] = float(line.split(":")[1].strip())
                    except:
                        pass

    m.update({
        "cfg": cfg,
        "out_dir": str(out_dir),
        "nx": nx, "ny": ny, "kx": KX, "ky": KY,
        "lam": lam, "reg": reg, "knots": knots,
        "robust": robust, "density": dens,
        "ok": proc.returncode == 0,
        "time_sec": round(dt, 3),
    })
    if not m["ok"]:
        m["error"] = f"retcode={proc.returncode}"
        print(f"[warn] failed: {cfg} ({m['error']})")
        print(log[-500:])
    return m


def main():
    if len(sys.argv) < 2:
        print("Usage: python tuner.py path/to/your_points.ply")
        sys.exit(2)
    in_path = sys.argv[1]
    if not Path(in_path).exists():
        print(f"[error] input file not found: {in_path}")
        sys.exit(1)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(GRID["nx"], GRID["ny"], GRID["lam"], GRID["reg"], GRID["knots"], GRID["rob"], GRID["dens"]))
    print(f"[info] total runs: {len(combos)}")
    results = []
    for i, (nx, ny, lam, reg, knots, robust, dens) in enumerate(combos, 1):
        print(f"[{i}/{len(combos)}] nx={nx} ny={ny} lam={lam} reg={reg} knots={knots} robust={robust} dens={dens}")
        res = run_one(in_path, nx, ny, lam, reg, knots, robust, dens)
        results.append(res)

    df = pd.DataFrame(results)
    csv_path = OUT_ROOT / "tuning_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"[info] saved: {csv_path}")

    df_ok = df[df["ok"] == True].copy()
    if df_ok.empty:
        print("[warn] no successful runs")
        return

    def show_top(metric, ascending):
        top = df_ok.sort_values(by=[metric, "time_sec"], ascending=[ascending, True]).head(5)
        print("\n" + "="*60)
        print(f"TOP-5 by {metric} ({'min' if ascending else 'max'}):")
        print(top[["cfg","RMSE","MAE","R2","MaxAbs","time_sec","out_dir"]].to_string(index=False))

    if "RMSE" in df_ok.columns: show_top("RMSE", ascending=True)
    if "R2"   in df_ok.columns: show_top("R2",   ascending=False)


if __name__ == "__main__":
    main()
