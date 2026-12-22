"""Does this tree still return what a pinned commit's engine returned, bit for bit?

    python tests/parity.py                 # compare every case with the pinned engine
    python tests/parity.py --show random-17   # print the first difference of one case
    python tests/parity.py --ref HEAD~3    # compare with another commit

For work that must not move a number: run it after every step. The cases are
real frames under the tracked runs' and the live profiles' own settings plus a
spread of others, and a few hundred random tapes (tests/tapes.py); each is
reduced to three digests -- trades with their dtypes, the equity curve's
bytes, the summary. The pinned engine runs once per set of cases and its
digests are kept in tests/.cache, so a repeat costs this tree's own time only.

After a change that is meant to move results, set REF to the commit that made it.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import subprocess
import sys
import tarfile
import time
from pathlib import Path

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
CACHE = TESTS / ".cache"

# The last engine that visited every bar, before the event loop.
REF = "caa8d0a"
RANDOM_CASES = 400
# Keys the pinned engine still writes in a summary for knobs this tree has
# removed: left out of the comparison, there where they hold the default.
GONE = {
    ("params", "mean_kind"): "sma",
    ("params", "fx", "sweep"): "end",
    ("params", "fx", "cost_bps"): 0.0,
    ("fx_accounts", "sweep"): "end",
    ("fx_accounts", "cost_bps"): 0.0,
    ("fx_accounts", "conversions"): 2,
    ("fx_accounts", "conversion_cost_twd"): 0.0,
}
TRACKED = ("ccf_umc_best", "qff_tsm_best", "qff_tsm_recommended")


# ---- one side: run every case in this process's engine ----


def cases(only: str | None):
    """(name, function returning a result) for every case, on whichever engine is imported."""
    from dataclasses import replace

    from backtest import engine as E
    from lib import paths
    from lib.pairs import get_pair
    from lib.profiles import PROFILES
    try:
        from backtest.cli import argv_from_record
    except ImportError:  # the pinned tree is from before backtest/cli.py
        from report.reproduce import session_args, threshold_args

        def argv_from_record(record):
            return ["--pair", record["pair"], *threshold_args(record["params"]), *session_args(record)]
    from tapes import random_case

    def here(path):  # a data path of the imported tree, in this repo: the pinned tree has no data
        return REPO / Path(path).relative_to(paths.REPO_ROOT)

    frames: dict = {}

    def frame_of(spec):
        if spec.name not in frames:
            frames[spec.name] = E.load_spread_frame(here(paths.feature(spec.name, "spread_1m")), spec)
        return frames[spec.name]

    def real(argv, **knobs):
        args = E.parse_args(argv)
        spec, params = E.spec_from_args(args), replace(E.params_from_args(args), **knobs)
        if spec.funding_bars is not None:
            spec = replace(spec, funding_bars=here(spec.funding_bars))
        return lambda: E.run_backtest(frame_of(spec), spec, params)

    out = {}
    for tag in TRACKED:
        record = json.loads((REPO / "data" / "runs" / tag / "summary.json").read_text(encoding="utf-8"))
        out[f"run-{tag}"] = real(argv_from_record(record))
    for name, by_pair in PROFILES.items():
        for pair, profile in by_pair.items():
            out[f"profile-{name}-{pair}"] = real(profile.argv)
    for pair in ("qff_tsm", "ccf_umc", "ccf_umc_ovn"):
        for window, entry_z, exit_z in ((390, 1.5, 0.0), (2340, 3.0, 0.5)):
            flags = ["--pair", pair, "--window", str(window), "--entry-z", str(entry_z), "--exit-z", str(exit_z)]
            out[f"real-{pair}-w{window}"] = real(flags)
            out[f"real-{pair}-w{window}-accounts"] = real(flags, fx_accounting="accounts")
    qff = ["--pair", "qff_tsm", "--window", "1950", "--entry-z", "2", "--exit-z", "0.25"]
    out["real-qff_tsm-funding"] = real([*qff, "--funding"])
    out["real-qff_tsm-funding-accounts"] = real([*qff, "--funding", "--fx-accounting", "accounts"])
    ovn = ["--pair", "ccf_umc_ovn", "--window", "1560", "--entry-z", "1.25", "--exit-z", "0.5"]
    out["real-ccf_umc_ovn-rth"] = real([*ovn, "--entry-sessions", "rth", "--exit-sessions", "rth"])
    for pair in ("qff_tsm", "ccf_umc", "ccf_umc_ovn"):
        spec = get_pair(pair)
        out[f"frame-{pair}"] = lambda spec=spec: frame_of(spec)
    for seed in range(RANDOM_CASES):
        out[f"random-{seed}"] = lambda seed=seed: E.run_backtest(*random_case(seed))
    # what a run is refused for, word for word
    for name, bad in {
        "window": {"window": 5000}, "short": {"window": 1}, "scale": {"displacement_scale": 0.0},
        "funding": {"funding": True}, "night": {"night_entry_z": 1.0},
        "book": {"book_cost": "x"}, "stats": {"stats_source": "x"},
    }.items():
        def refused(bad=bad):
            frame, spec, params = random_case(8)  # an RTH pair with no funding
            spec = replace(spec, session_model="us_rth", funding_bars=None, entry_sessions="all", exit_sessions="all")
            keep = replace(E.Params(10, 1.5, 0.0), **bad)
            return E.run_backtest(frame[~E.ovn_bars(E.pd.DatetimeIndex(frame["timestamp"]))].reset_index(drop=True), spec, keep)
        out[f"refused-{name}"] = refused
    return [(k, fn) for k, fn in out.items() if only is None or k == only]


def outcome(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - what it refuses is part of the answer
        return f"{type(exc).__name__}: {exc}"


def table_digest(table) -> str:
    h = hashlib.sha256()
    for column in table.columns:
        values = table[column]
        h.update(f"{column}|{values.dtype}|".encode())
        if values.dtype.kind in "fiub":
            h.update(values.to_numpy().tobytes())
        elif values.dtype.kind == "M":
            h.update(values.astype("int64").to_numpy().tobytes())
        else:
            h.update(repr(values.tolist()).encode())
    return h.hexdigest()[:16]


def without(block: dict, gone: dict, path: tuple = ()) -> dict:
    """The summary less the keys in ``gone``, where they say nothing."""
    out = {}
    for key, value in block.items():
        here = (*path, key)
        if here in gone and gone[here] == value:
            continue
        out[key] = without(value, gone, here) if isinstance(value, dict) else value
    return out


def digest(result) -> list[str]:
    if isinstance(result, str):
        return [result]
    if not isinstance(result, dict):
        return [table_digest(result)]
    summary = hashlib.sha256(repr(without(result["summary"], GONE)).encode()).hexdigest()[:16]
    return [table_digest(result["trades"]), table_digest(result["equity"]), summary]


def emit(scripts: Path, only: str | None) -> dict | object:
    sys.path[:0] = [str(scripts), str(TESTS)]
    results = {name: outcome(fn) if only else digest(outcome(fn)) for name, fn in cases(only)}
    return results[only] if only else results


# ---- both sides ----


def run_side(scripts: Path, only: str | None = None):
    argv = [sys.executable, str(Path(__file__).resolve()), "--emit", str(scripts)]
    done = subprocess.run(argv + (["--show", only] if only else []), capture_output=True)
    if done.returncode:
        raise SystemExit(f"{scripts} failed:\n{done.stderr.decode('utf-8', 'replace')}")
    return pickle.loads(done.stdout)


def git(*args: str) -> bytes:
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True)
    if done.returncode:
        raise SystemExit(f"parity needs git {' '.join(args)}: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def pinned_tree(sha: str) -> Path:
    """The commit's scripts/, unpacked once under tests/.cache."""
    target = CACHE / sha
    if not (target / "scripts").exists():
        with tarfile.open(fileobj=io.BytesIO(git("archive", sha, "scripts"))) as tar:
            tar.extractall(target, filter="data")
    return target / "scripts"


def inputs_key() -> str:
    """Everything a pinned digest depends on besides the commit: the cases, the data they read."""
    h = hashlib.sha256()
    for name in ("parity.py", "tapes.py", "synthetic.py"):
        h.update((TESTS / name).read_bytes())
    for tag in TRACKED:
        h.update((REPO / "data" / "runs" / tag / "summary.json").read_bytes())
    data = [*(REPO / "data" / "features").glob("*/spread_1m.csv"), *(REPO / "data" / "funding").glob("*.csv")]
    for path in sorted(data):
        stat = path.stat()
        h.update(f"{path.name}|{path.parent.name}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def show(name: str, sha: str) -> int:
    old, new = run_side(pinned_tree(sha), name), run_side(REPO / "scripts", name)
    if isinstance(old, str) or isinstance(new, str):
        print(f"pinned: {old if isinstance(old, str) else 'a result'}\nthis:   {new if isinstance(new, str) else 'a result'}")
        return 0
    if not isinstance(old, dict):
        old, new = {"trades": old}, {"trades": new}
    print(f"{name}: {len(old['trades'])} rows pinned, {len(new['trades'])} here")
    for part in ("trades", "equity"):
        if part not in old:
            continue
        a, b = old[part], new[part]
        for column in a.columns.union(b.columns, sort=False):
            if column not in a or column not in b:
                print(f"  {part}.{column}: only {'here' if column in b else 'pinned'}")
                continue
            x, y = a[column], b[column]
            if x.dtype != y.dtype:
                print(f"  {part}.{column}: dtype {x.dtype} -> {y.dtype}")
            m = min(len(x), len(y))
            differs = [i for i in range(m) if x.iloc[i] != y.iloc[i] and not (x.iloc[i] != x.iloc[i] and y.iloc[i] != y.iloc[i])]
            if differs:
                i = differs[0]
                print(f"  {part}.{column}: {len(differs)} rows differ, first {i}: {x.iloc[i]!r} -> {y.iloc[i]!r}")
    for key in {**old.get("summary", {}), **new.get("summary", {})}:
        x, y = old["summary"].get(key), new["summary"].get(key)
        if repr(x) != repr(y):
            print(f"  summary.{key}: {x!r} -> {y!r}")
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default=REF, help="the commit whose engine is the reference")
    parser.add_argument("--show", metavar="CASE", help="print how one case differs")
    parser.add_argument("--emit", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.emit:
        out = sys.stdout.buffer
        sys.stdout = sys.stderr  # nothing an engine prints may land in the pickle
        out.write(pickle.dumps(emit(args.emit, args.show)))
        return 0
    sha = git("rev-parse", "--verify", f"{args.ref}^{{commit}}").decode().strip()
    if args.show:
        return show(args.show, sha)

    start = time.perf_counter()
    kept = CACHE / f"digests-{sha[:12]}-{inputs_key()}.json"
    if kept.exists():
        old = json.loads(kept.read_text(encoding="utf-8"))
    else:
        print(f"running {sha[:7]}'s engine once for this set of cases ...", flush=True)
        old = run_side(pinned_tree(sha))
        for stale in CACHE.glob(f"digests-{sha[:12]}-*.json"):
            stale.unlink()
        kept.write_text(json.dumps(old), encoding="utf-8")
    new = run_side(REPO / "scripts")
    wrong = [name for name in {**old, **new} if old.get(name) != new.get(name)]
    if len(new) < RANDOM_CASES:
        raise SystemExit("parity ran fewer cases than it has: it proves nothing")
    for name in wrong[:20]:
        parts = [p for p, a, b in zip(("trades", "equity", "summary"), old.get(name, []), new.get(name, [])) if a != b]
        print(f"DIFFERS {name}: {', '.join(parts) or 'outcome'}   (python tests/parity.py --show {name})")
    print(f"{len(new) - len(wrong)}/{len(new)} cases identical to {sha[:7]} in {time.perf_counter() - start:.1f}s")
    return 1 if wrong else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
