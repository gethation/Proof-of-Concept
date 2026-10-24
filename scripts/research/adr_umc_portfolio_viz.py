"""The capital-allocation study's results as small JSON tables, for its dashboard.

    python scripts/research/adr_umc_portfolio_viz.py

Reads round1.csv, round2.csv, round3.csv, round3_stress.csv and the facts
files; re-runs nothing. Writes data/runs/study_adr_umc_portfolio/viz/*.json,
each an array of row objects.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from research.adr_umc_portfolio import OUT  # noqa: E402

VIZ = OUT / "viz"


def write(name: str, rows: list[dict]) -> None:
    VIZ.mkdir(parents=True, exist_ok=True)
    path = VIZ / f"{name}.json"
    path.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path} ({len(rows)} rows)")


def r(x: float, nd: int = 0) -> float:
    return round(float(x), nd)


def main() -> int:
    r1 = pd.read_csv(OUT / "round1.csv")
    r2 = pd.read_csv(OUT / "round2.csv")
    r3 = pd.read_csv(OUT / "round3.csv")
    st = pd.read_csv(OUT / "round3_stress.csv")
    f2 = json.loads((OUT / "round2_facts.json").read_text(encoding="utf-8"))
    f3 = json.loads((OUT / "round3_facts.json").read_text(encoding="utf-8"))

    # 1. the frontier: the recommended rule, and UMC alone, at today's capital
    rec = r3[r3["scheme"] == "R recommended"]
    umc = r2[r2["scheme"] == "F0 UMC only"]
    frontier = []
    for _, x in rec.iterrows():
        frontier.append({
            "key": f"rec {int(x.capital)}", "scheme": "組合規則", "capital": int(x.capital),
            "k_ccf": int(x.k_U), "k_ozf": int(x.k_A), "k_vpf": int(x.k_V),
            "expected_per_month": r(x.net_expect_per_month), "net_full": r(x.net_full),
            "max_drawdown": r(x.max_drawdown, 4), "sharpe": r(x.sharpe_full, 2), "required": r(x.peak_need),
        })
    for _, x in umc.iterrows():
        frontier.append({
            "key": f"umc {int(x.capital)}", "scheme": "只做 UMC", "capital": int(x.capital),
            "k_ccf": int(x.k_U), "k_ozf": 0, "k_vpf": 0,
            "expected_per_month": r(x.net_expect_per_month), "net_full": r(x.net_full),
            "max_drawdown": r(x.max_drawdown, 4), "sharpe": r(x.sharpe_full, 2), "required": r(x.peak_need),
        })
    write("frontier", frontier)

    # 2. round by round: each round's best and the variants it tried
    names = [
        (1, r1[(r1["scenario"] == "base") & (r1["scheme"] == "S3 one pool, optimised")], "第一輪最佳（舊資金算法）", "r1_best"),
        (2, r2[r2["scheme"] == "F3 one pool, optimised"], "第二輪固定口數最佳", "r2_fixed"),
        (2, r2[r2["scheme"] == "D1 dynamic, worst-case reservation"], "第二輪先到先得", "r2_dynamic"),
        (2, r2[r2["scheme"] == "D2 dynamic, p90 reservation"], "第二輪放寬預留（會超過資金）", "r2_light"),
        (2, r2[r2["scheme"] == "V one pool, ASX in minis"], "第二輪 ASX 全用小型", "r2_minis"),
        (3, r3[r3["scheme"] == "R recommended"], "第三輪組合規則", "r3_rule"),
        (3, r3[r3["scheme"] == "W chosen on 31 July"], "7/31 決定的同一規則", "r3_july"),
    ]
    rounds = []
    for rnd, df, label, sid in names:
        for _, x in df.iterrows():
            if sid == "r2_light":
                over = int(x.days_over_capital) > 0
                note = f"{int(x.days_over_capital)} 天超過資金" if over else ""
            elif sid == "r3_july":
                over = bool(x.aug_oct_need_over_capital)
                note = "8–10 月價格下超過資金" if over else ""
            else:
                over, note = False, ""
            rounds.append({
                "key": f"{sid} {int(x.capital)}", "series": sid, "round": rnd, "scheme": label,
                "capital": int(x.capital), "expected_per_month": r(x.net_expect_per_month),
                "over_capital": over, "note": note,
            })
    write("rounds", rounds)

    # 3. stress: the recommended counts held, books rescaled
    labels = {"ASX book x1.5": "ASX 成本 ×1.5", "ASX book x2": "ASX 成本 ×2",
              "UMC book x1.5": "UMC 成本 ×1.5", "both x1.5": "兩者 ×1.5"}
    stress = []
    # Unstressed: each book is linear in its count, so UMC's part is its count
    # times its August-October rate per contract and ASX's is the rest.
    rate_u = f2["rate_per_contract_month"]["U"]
    for _, x in rec.iterrows():
        umc_part = int(x.k_U) * rate_u
        stress.append({"key": f"none {int(x.capital)}", "stress": "無", "order": 0, "capital": int(x.capital),
                       "total": r(x.net_expect_per_month), "umc_part": r(umc_part),
                       "asx_part": r(x.net_expect_per_month - umc_part)})
    order = {v: i + 1 for i, v in enumerate(labels.values())}
    for _, x in st.iterrows():
        lab = labels[x.stress]
        stress.append({"key": f"{x.stress} {int(x.capital)}", "stress": lab, "order": order[lab],
                       "capital": int(x.capital), "total": r(x.net_expect_per_month),
                       "umc_part": r(x.umc_part), "asx_part": r(x.asx_part)})
    write("stress", stress)

    # 4. the two strategies, per contract, today
    strategies = [
        {"strategy": "UMC", "contract": "1 口 CCF", "required_per_contract": r(f2["reserve_worst"]["U"]),
         "rate_aug_oct": r(f2["rate_per_contract_month"]["U"]), "rate_may_jul": r(f3["rate_may_jul"]["U"]),
         "cap_contracts": int(f2["caps"]["U"])},
        {"strategy": "ASX", "contract": "1 口 OZF", "required_per_contract": r(f2["reserve_worst"]["A"]),
         "rate_aug_oct": r(f2["rate_per_contract_month"]["A"]), "rate_may_jul": r(f3["rate_may_jul"]["A"]),
         "cap_contracts": int(f2["caps"]["A"])},
    ]
    for s in strategies:
        s["per_million_aug_oct"] = r(s["rate_aug_oct"] / s["required_per_contract"] * 1e6)
    write("strategies", strategies)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
