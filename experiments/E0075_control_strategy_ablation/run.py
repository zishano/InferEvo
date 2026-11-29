"""E0075 (spec 15: ablation of component control strategies): which
regression-selection strategy catches a fault in a candidate engine change,
at what cost?

For each engine change on inferevo/phase1-base (the promoted mechanisms and
the SIM-DEFECT-4 fix), the commit's tree is exported (git archive, scratch
dir), one deterministic mutation is applied to an added line of its largest
changed source file (comparison / arithmetic operator swapped), the tree is
built, and every runnable test unit of the registry (Rust unit modules, Rust
integration tests, engine Python tests) runs once. A strategy detects the
fault iff a unit it selects fails:
  impact   reverse-dependency closure of the changed files (Registry.tests_for;
           what `mechanisms.manage check` runs)
  changed  only test units in the changed files themselves
  full     every unit
  none     no regression tests (default-off identity only)
Cost = units selected and their summed wall time.

    ./ie.sh experiments/E0075_control_strategy_ablation/run.py [--baseline] [<commit> ...]
"""
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adapters.engines import ROOT
from mechanisms.registry import Registry

HERE = Path(__file__).parent
ENGINE = ROOT / "engines" / "simthesizer"
VENV = ENGINE / ".venv"
COMMITS = ["60dc2d0", "19d4f37", "54eecb0", "8d70c15", "88f77c2", "9a9b3b7", "a2f0da6", "107e2a0"]
SWAPS = [(" <= ", " < "), (" >= ", " > "), (" == ", " != "), (" < ", " <= "), (" > ", " >= "), (" + ", " - ")]


def git(*args):
    return subprocess.run(["git", "-C", str(ENGINE), *args], check=True, capture_output=True, text=True).stdout


def mutate(tree: Path, commit: str):
    """Swap the first operator on an added non-test line of the commit's largest changed source file."""
    stats = [l.split("\t") for l in git("diff", "--numstat", f"{commit}~1", commit).splitlines()]
    files = sorted((int(a), f) for a, _, f in stats if a != "-" and re.search(r"\.(rs|py)$", f)
                   and "/tests/" not in f and not f.startswith("tests/"))
    for _, f in reversed(files):
        added = [l[1:] for l in git("diff", "-U0", f"{commit}~1", commit, "--", f).splitlines()
                 if l.startswith("+") and not l.startswith("+++")]
        text = (tree / f).read_text()
        cut = text.find("#[cfg(test)]") if f.endswith(".rs") else -1   # never mutate test code
        product = text if cut < 0 else text[:cut]
        for line in added:
            if line not in product:
                continue
            s = line.strip()
            if s.startswith(("#", "//", "assert", "ensure!", "debug_assert")) or "fn test" in s:
                continue
            for a, b in SWAPS:
                if a in line and text.count(line) == 1:
                    (tree / f).write_text(text.replace(line, line.replace(a, b, 1)))
                    return {"file": f, "before": s, "after": line.replace(a, b, 1).strip()}
    return None


def run_units(tree: Path):
    reg = Registry({"sim": tree})
    units = sorted((c for c in reg.c.values() if c.test and c.id.startswith("sim:")), key=lambda c: c.id)
    env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
    env.update(UV_PROJECT_ENVIRONMENT=str(VENV), INFEREVO_SIMTHESIZER=str(tree))
    cwd = {"sim": tree, "sim-tests": tree / "tests"}

    def one(u):
        cmd = [str(VENV / "bin/python") if c == ".venv/bin/python" else c for c in u.test["cmd"]]
        import time
        t0 = time.perf_counter()
        try:
            r = subprocess.run(cmd, cwd=cwd.get(u.test["cwd"], u.test["cwd"]), env=dict(env, **u.test.get("env", {})),
                               capture_output=True, text=True, timeout=1800)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        return u.id, {"rc": rc, "wall_s": round(time.perf_counter() - t0, 1)}
    rust = [u for u in units if u.test["kind"].startswith("rust")]
    res = dict(one(u) for u in rust)
    with ThreadPoolExecutor(8) as pool:
        res.update(pool.map(one, [u for u in units if u not in rust]))
    return reg, res


def export(commit: str, tmp: Path) -> Path:
    tree = tmp / commit
    tree.mkdir()
    subprocess.run(f"git -C {ENGINE} archive {commit} | tar -x -C {tree}", shell=True, check=True)
    return tree


def build(tree: Path):
    for profile in (["--release"], []):
        subprocess.run(["cargo", "build", "--locked", "-q", *profile], cwd=tree, check=True, capture_output=True)


def main(args):
    out = HERE / "result.json"
    data = json.loads(out.read_text()) if out.exists() else {}
    scratch = Path(__import__("os").environ.get("E0075_TMP", tempfile.gettempdir()))
    with tempfile.TemporaryDirectory(prefix="e0075-", dir=scratch) as tmp:
        tmp = Path(tmp)
        if args and args[0] == "--baseline":
            tree = export("HEAD", tmp)
            build(tree)
            _, res = run_units(tree)
            data["baseline_HEAD"] = {"failing": sorted(k for k, v in res.items() if v["rc"] != 0),
                                     "units": len(res), "wall_s": round(sum(v["wall_s"] for v in res.values()))}
            print(json.dumps(data["baseline_HEAD"]))
        for commit in [a for a in args if not a.startswith("--")] or ([] if args else COMMITS):
            tree = export(commit, tmp)
            m = mutate(tree, commit)
            if m is None:
                data[commit] = {"mutation": None}
                continue
            try:
                build(tree)
                built = True
            except subprocess.CalledProcessError:
                built = False                  # does not compile: every strategy that builds catches it
            reg = Registry({"sim": tree})
            changed, _ = reg.from_files("simthesizer", git("diff", "--name-only", f"{commit}~1", commit).split())
            sel = {"impact": {c.id for c in reg.tests_for(changed) if c.id.startswith("sim:")},
                   "changed": {c for c in changed if reg.c[c].test}, "none": set()}
            if built:
                _, res = run_units(tree)
                sel["full"] = set(res)
                failed = {k for k, v in res.items() if v["rc"] != 0} - set(data.get("baseline_HEAD", {}).get("failing", []))
                strat = {s: {"detected": bool(ids & failed), "units": len(ids),
                             "wall_s": round(sum(res[i]["wall_s"] for i in ids if i in res))} for s, ids in sel.items()}
            else:
                failed, strat = {"<build>"}, {s: {"detected": s != "none", "units": len(ids)} for s, ids in
                                              dict(sel, full={c for c in reg.c if c.startswith("sim:") and reg.c[c].test}).items()}
            data[commit] = {"mutation": m, "built": built, "failed_units": sorted(failed), "strategies": strat}
            print(commit, m["file"], "|", m["before"][:60], "->", m["after"][:60], "|",
                  {s: (v["detected"], v["units"]) for s, v in strat.items()}, flush=True)
            out.write_text(json.dumps(data, indent=1))
            subprocess.run(["rm", "-rf", str(tree)])
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
