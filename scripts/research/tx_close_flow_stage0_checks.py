"""Post-hoc checks on stage 0 of docs/tx_close_flow_plan.md (not preregistered).

Stage 0 found the close-window momentum strong in 2026-01..06 and gone in
07..11, the opposite of the AUM prediction. These checks ask where it went:
per-month slopes for window A, and whether the slope moved to an earlier
window (auction B, pre-close C) or is generic intraday momentum (placebo P).
Reads stage0_days.csv; writes stage0_checks.txt.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib import paths  # noqa: E402

OUT = paths.RUNS / "study_tx_close_flow"
# window -> (signal minute, entry at +1, exit)
WINDOWS = {"P 12:30-12:44": ("12:29", "12:30", "12:44"),
           "C 13:00-13:29": ("12:59", "13:00", "13:29"),
           "B 13:25-13:29": ("13:24", "13:25", "13:29"),
           "A 13:30-13:44": ("13:29", "13:30", "13:44")}
COST_RT_BPS = 1.46  # stage-0 median at 1x
K = 0.005


def slope_t(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 8:
        return np.nan, np.nan, len(x)
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    se = np.sqrt(np.linalg.inv(X.T @ X)[1, 1] * (e @ e) / (len(x) - 2))
    return b[1], b[1] / se, len(x)


def rule(sig: np.ndarray, y: np.ndarray, cost_mult: float) -> tuple[float, float, int]:
    pos = np.where(sig >= K, 1, np.where(sig <= -K, -1, 0))
    m = (pos != 0) & np.isfinite(y)
    net = pos[m] * y[m] - cost_mult * COST_RT_BPS
    if m.sum() < 3:
        return np.nan, np.nan, int(m.sum())
    return net.mean(), net.mean() / (net.std(ddof=1) / np.sqrt(m.sum())), int(m.sum())


def main() -> int:
    d = pd.read_csv(OUT / "stage0_days.csv")
    d["month"] = d["trade_date"].str[:7]
    d["half"] = np.where(d["trade_date"] < "2026-07-01", "01..06", "07..11")
    lines: list[str] = []
    p = lines.append
    p("Post-hoc, not preregistered. Fills at +1, exit at window end; slope in bps per 1% of r.")
    p("")
    p("== slope by half, each window (signal = r from previous 13:29 to the signal minute)")
    for name, (sig_m, ent, ex) in WINDOWS.items():
        sig = np.log(d[sig_m] / d["prev_1329_for_13:29"]).to_numpy()
        y = (np.log(d[ex] / d[ent]) * 1e4).to_numpy()
        parts = []
        for h in ("01..06", "07..11"):
            m = (d["half"] == h).to_numpy()
            s, t, n = slope_t(sig[m] * 100, y[m])
            r1, rt1, nt = rule(sig[m], y[m], 1.0)
            r2, _, _ = rule(sig[m], y[m], 2.0)
            parts.append(f"{h}: slope {s:+.2f} (t {t:+.2f}, n {n}); rule {nt} tr net {r1:+.2f}/{r2:+.2f} bps (t {rt1:+.2f})")
        p(f"  {name}  " + " | ".join(parts))
    p("")
    p("== window A by month")
    sig = np.log(d["13:29"] / d["prev_1329_for_13:29"]).to_numpy()
    y = (np.log(d["13:44"] / d["13:30"]) * 1e4).to_numpy()
    for mth, g in d.groupby("month"):
        m = (d["month"] == mth).to_numpy()
        s, t, n = slope_t(sig[m] * 100, y[m])
        r1, _, nt = rule(sig[m], y[m], 1.0)
        p(f"  {mth}: n {n:2d}, AUM ~{g['aum_bn'].median():5.0f}bn, sd r {np.nanstd(sig[m]) * 100:.2f}%, "
          f"slope {s:+6.2f} (t {t:+.2f}), rule {nt:2d} tr net {r1:+6.2f} bps")
    p("")
    p("== window A: is 07..11 lost to the crash days? (Spearman, and OLS without |r| > 3% days)")
    for h in ("01..06", "07..11"):
        m = (d["half"] == h).to_numpy() & np.isfinite(sig) & np.isfinite(y)
        rho = pd.Series(sig[m]).rank().corr(pd.Series(y[m]).rank())
        calm = m & (np.abs(sig) <= 0.03)
        s, t, n = slope_t(sig[calm] * 100, y[calm])
        r1, rt1, nt = rule(sig[calm], y[calm], 1.0)
        r2, _, _ = rule(sig[calm], y[calm], 2.0)
        p(f"  {h}: Spearman {rho:+.3f} (n {m.sum()}); |r|<=3%: slope {s:+.2f} (t {t:+.2f}, n {n}), "
          f"rule {nt} tr net {r1:+.2f}/{r2:+.2f} bps (t {rt1:+.2f}); days dropped {int(m.sum() - calm.sum())}")
    text = "\n".join(lines)
    print(text)
    (OUT / "stage0_checks.txt").write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
