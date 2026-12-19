#!/usr/bin/env python3
"""
Full NanoTPU regression:  lint -> generate tests -> compile -> simulate -> report

    python3 scripts/run_regression.py              # N = 4, 8, 16
    python3 scripts/run_regression.py --n 8 --seeds 20
"""
import os
import sys
import json
import time
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sw"))
from nanotpu.config import TPUConfig   # noqa: E402
import gen_tests                       # noqa: E402


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)


def compile_tb(cfg):
    r = sh(f"{ROOT}/scripts/compile_sim.sh {cfg.N} {cfg.UB_AW} {cfg.ACC_AW} {cfg.WB_AW} {cfg.IMEM_AW}")
    if r.returncode:
        print(r.stdout, r.stderr)
        sys.exit("compile failed")
    return r.stdout.strip().splitlines()[-1]


def run_test(vvp, tdir, vcd=False):
    t0 = time.time()
    r = sh(f"vvp -n {vvp} +TESTDIR={tdir} {'+VCD' if vcd else ''}")
    with open(os.path.join(tdir, "sim.log"), "w") as f:
        f.write(r.stdout + r.stderr)
    res = {}
    try:
        for line in open(os.path.join(tdir, "rtl_result.txt")):
            k, v = line.split()
            res[k] = int(v) if v.lstrip("-").isdigit() else v
    except FileNotFoundError:
        res["status"] = "NO_RESULT"
    meta = json.load(open(os.path.join(tdir, "meta.json")))
    if meta.get("expect_error"):
        res["status"] = "PASS" if res.get("error") == 1 else "FAIL"
    res["name"] = meta["name"]
    res["meta"] = meta
    res["wall_s"] = round(time.time() - t0, 2)
    return res


def run_config(n, seeds, jobs):
    cfg = TPUConfig(N=n)
    tdir = os.path.join(ROOT, "sim", "tests", f"N{n}")
    names = gen_tests.gen_all(cfg, tdir, seeds)
    vvp = compile_tb(cfg)
    with ThreadPoolExecutor(jobs) as ex:
        results = list(ex.map(lambda nm: run_test(vvp, os.path.join(tdir, nm)), names))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="*", default=[4, 8, 16])
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args()

    print("== lint ==")
    r = sh(f"{ROOT}/scripts/lint.sh")
    print(r.stdout.strip() or r.stderr)
    if r.returncode:
        sys.exit("lint failed")

    os.makedirs(os.path.join(ROOT, "sim", "results"), exist_ok=True)
    allres, total_fail = {}, 0
    lines = ["# NanoTPU regression results", "",
             "| N | test | status | cycles | active rows | instrs | stalls | checks | mismatches |",
             "|---|------|--------|-------:|------------:|-------:|-------:|-------:|-----------:|"]
    for n in a.n:
        print(f"== N={n} ==")
        res = run_config(n, a.seeds, a.jobs)
        allres[n] = res
        for x in res:
            ok = x["status"] == "PASS"
            total_fail += 0 if ok else 1
            print(f"  {x['name']:<28} {x['status']:<5} cycles={x.get('cycles', '-'):>6} "
                  f"checks={x.get('checks', '-'):>6} mism={x.get('mismatches', '-')}")
            lines.append(f"| {n} | {x['name']} | {x['status']} | {x.get('cycles', '-')} | "
                         f"{x.get('active', '-')} | {x.get('instrs', '-')} | {x.get('stalls', '-')} | "
                         f"{x.get('checks', '-')} | {x.get('mismatches', '-')} |")
    ntests = sum(len(v) for v in allres.values())
    lines += ["", f"**{ntests - total_fail} / {ntests} tests passed.**"]
    open(os.path.join(ROOT, "sim", "results", "regression.md"), "w").write("\n".join(lines) + "\n")
    json.dump({str(k): [{kk: vv for kk, vv in x.items() if kk != "meta"} for x in v]
               for k, v in allres.items()},
              open(os.path.join(ROOT, "sim", "results", "regression.json"), "w"), indent=1)
    print(f"\n{ntests - total_fail}/{ntests} PASS")
    sys.exit(1 if total_fail else 0)


if __name__ == "__main__":
    main()
