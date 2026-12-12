"""Latency and users-at-once tables on CPU from the raw run files (results/raw/, or your own latency_matrix.sh /
serve_bench.sh output in the same layout).

    python score_speed.py --raw ../results/raw --out speed_scores.json [--check ../results/xarch/XAB_SCORES.json] [--tol 0]

Batch-1 latency (latency_b1.py runs, one fresh engine per run, ABBA block order inside a job):
  per arm: mean / p50 / p95 ms per clip pooled over all its runs (600 clips per run for the 600-clip workload, 200 for
  the 200-clip accuracy mix); per duration bucket means; ratio vs Rumble bf16 (R16) = per (job part, block) ratio of the
  two run means, mean and 95 % t-interval over those pairs. Folders of one cell (lat600a-p1 .. -p4) are pooled.
Users at once (loadgen.py against one vLLM OpenAI server, closed loop): per level the mean over the arm's sessions of
  audio seconds per second, request p50 / p95 latency; device memory = max over sessions.
Folders: latency/<cell>_<GPU>/{STATUS.json, b1_<ARM>_blk<k>.json}; users_at_once/<folder>/load_<ARM>_r<k>_<GPU>.json
(a folder named <GPU>_<ARM> holds that model plus, optionally, an R16 anchor session; any other folder name is read as a
multi-model serve_bench.sh run).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TCRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
ORDER = ["R16", "R8", "VS16", "VS4", "TW", "TC4"]
GPUS = ["gpu"]   # GPU key of the published run folders (latency_matrix.sh / serve_bench.sh: GPU_KEY, default "gpu")
load = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731


def gpu_of(name):
    for g in sorted(GPUS, key=len, reverse=True):
        if g in name:
            return g
    return name.split("_", 1)[1] if "_" in name else name     # another GPU: everything after the cell / tag


def latency(raw):
    groups = defaultdict(list)                       # "lat600a|GPU" -> [(cell, dir)]
    for d in sorted(glob.glob(f"{raw}/latency/*")):
        dn = os.path.basename(d); gk = gpu_of(dn); cell = dn.split("_")[0]
        m = re.match(r"^(lat600|mix200)(a|b)?(?:-p\d+)?$", cell)
        group = f"{m.group(1)}{m.group(2) or ''}|{gk}" if m else f"{cell}|{gk}"
        groups[group].append((cell, d))
    out = {}
    for group, items in sorted(groups.items()):
        runs = defaultdict(dict)
        for cell, d in items:
            st = load(f"{d}/STATUS.json")
            assert not (st.get("failed_runs") or st.get("invalid_runs") or st.get("yielded")), f"{d}: incomplete job {st}"
            for p in glob.glob(f"{d}/b1_*.json"):
                arm, blk = re.match(r"b1_(\w+?)_blk(\d+)\.json$", os.path.basename(p)).groups()
                j = load(p)
                runs[arm][(cell, int(blk))] = j
        c = {"cells": sorted({cell for cell, _ in items}), "arms": {}}
        ns = {len(j["b1"]["rows"]) for bl in runs.values() for j in bl.values()}
        assert len(ns) == 1, f"{group}: runs with different clip counts {ns}"
        c["clips_per_run"] = ns.pop()
        for arm, bl in runs.items():
            ms = np.concatenate([[r["ms"] for r in j["b1"]["rows"]] for j in bl.values()])
            secs = np.concatenate([[r["seconds"] for r in j["b1"]["rows"]] for j in bl.values()])
            a = {"runs": len(bl), "mean_ms": round(float(ms.mean()), 1), "p50_ms": round(float(np.median(ms)), 1),
                 "p95_ms": round(float(np.percentile(ms, 95)), 1), "rtf": round(float(ms.sum() / 1000 / secs.sum()), 5),
                 "tok_per_clip": round(float(np.mean([r["ntok"] for j in bl.values() for r in j["b1"]["rows"]])), 2),
                 "cap_hits_per_run": round(sum(f == "length" for j in bl.values() for r in j["b1"]["rows"] for f in r["finish"]) / len(bl), 1)}
            for b_ in ("short", "mid", "long"):
                v = [r["ms"] for j in bl.values() for r in j["b1"]["rows"] if r["bucket"] == b_]
                if v:
                    a[f"mean_ms_{b_}"] = round(float(np.mean(v)), 1)
            c["arms"][arm] = a
        if "R16" in runs:
            for arm, bl in runs.items():
                common = sorted(set(bl) & set(runs["R16"]))
                if arm == "R16" or len(common) < 2:
                    continue
                rr = np.array([bl[k]["b1"]["mean"] / runs["R16"][k]["b1"]["mean"] for k in common])
                h = TCRIT.get(len(rr) - 1, 2.0) * rr.std(ddof=1) / math.sqrt(len(rr))
                c["arms"][arm].update(x_R16=round(float(rr.mean()), 3),
                                      x_R16_ci95=[round(float(rr.mean() - h), 3), round(float(rr.mean() + h), 3)],
                                      x_R16_pairs=len(rr))
        out[group] = c
    return out


def finished(j):
    """a load-test session that ran to the end: the shipped files carry "complete", loadgen.py writes "end" """
    return bool(j.get("complete") or ("end" in j and not j.get("fatal")))


def users_at_once(raw):
    out = {}
    for d in sorted(glob.glob(f"{raw}/users_at_once/*")):
        dn = os.path.basename(d); own = dn.split("_")[-1]
        multi = own not in ORDER                 # one folder with several models (serve_bench.sh CONFIGS="...")
        files = defaultdict(list)                # (GPU key from the file name, arm) -> finished sessions
        for f in sorted(glob.glob(f"{d}/load_*_r*_*.json")):
            m = re.match(r"load_([A-Z0-9]+)_r\d+_(.+)\.json$", os.path.basename(f))
            if m and m.group(1) in ORDER and finished(load(f)):
                files[(m.group(2), m.group(1))].append(f)
        for (gk, arm), fs in sorted(files.items(), key=lambda x: (x[0][0], ORDER.index(x[0][1]))):
            o = out.setdefault(gk, {"arms": {}, "anchor": {}})
            per = defaultdict(list)
            for f in fs:
                for lv in load(f)["levels"]:
                    per[lv["users_at_once"]].append(lv)
            assert len({len(v) for v in per.values()}) == 1, f"{d}: {arm} sessions ran different levels {sorted(per)}"
            agg = {}
            for C, lvs in sorted(per.items()):
                g = lambda k: [lv[k] for lv in lvs if lv.get(k) is not None]  # noqa: E731
                agg[C] = {k: (round(float(np.mean(g(k))), 1) if g(k) else None)
                          for k in ("audio_s_per_s", "req_per_s", "lat_ms_p50", "lat_ms_p95", "ttft_ms_p50")}
                agg[C]["mem_used_mib_max"] = max(g("mem_used_mib_max")) if g("mem_used_mib_max") else None
                agg[C]["errors"] = sum(g("errors")); agg[C]["cap_hits"] = sum(g("cap_hits")); agg[C]["sessions"] = len(lvs)
            if multi or arm == own:
                o["arms"][arm] = agg
            elif arm == "R16":
                o["anchor"][own] = agg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--check", default=""); ap.add_argument("--tol", type=float, default=0.0)
    a = ap.parse_args()
    res = {"latency": latency(a.raw), "users_at_once": users_at_once(a.raw)}
    for g, c in res["latency"].items():
        print(g, "  ".join(f"{m} {v['mean_ms']} ms" + (f" x{v['x_R16']} {v['x_R16_ci95']}" if "x_R16" in v else "")
                           for m, v in c["arms"].items()))
    for gk, o in res["users_at_once"].items():
        for m, agg in o["arms"].items():
            print(gk, m, "audio s/s by N:", {C: v["audio_s_per_s"] for C, v in agg.items()})
    Path(a.out).write_text(json.dumps(res, indent=1))
    if not a.check:
        return 0
    pub = load(a.check)
    bad, n = [], 0
    for g, c in res["latency"].items():
        pg = pub["latency"].get(g)
        if not pg:
            bad.append(f"latency {g}: not in the published file"); continue
        for m, v in c["arms"].items():
            for k, x in v.items():
                y = pg["arms"].get(m, {}).get(k)
                if y is None:
                    continue
                n += 1
                if (isinstance(x, list) and any(abs(p - q) > a.tol for p, q in zip(x, y))) or \
                        (not isinstance(x, list) and abs(x - y) > a.tol):
                    bad.append(f"latency {g} {m} {k}: {x} vs published {y}")
    for gk, o in res["users_at_once"].items():
        for kind in ("arms", "anchor"):
            for m, agg in o[kind].items():
                for C, v in agg.items():
                    y = pub["users_at_once"][gk][kind].get(m, {}).get(str(C))
                    if not y:
                        bad.append(f"users_at_once {gk} {kind} {m} N={C}: not published"); continue
                    for k in ("audio_s_per_s", "lat_ms_p50", "lat_ms_p95", "mem_used_mib_max", "errors", "cap_hits"):
                        if v.get(k) is not None and y.get(k) is not None:
                            n += 1
                            if abs(v[k] - y[k]) > a.tol:
                                bad.append(f"users_at_once {gk} {kind} {m} N={C} {k}: {v[k]} vs published {y[k]}")
    print(f"CHECK: {n} numbers compared,", "all match" if not bad else f"{len(bad)} differences")
    for b in bad:
        print("  ", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
