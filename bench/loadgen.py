#!/usr/bin/env python
"""Closed-loop load generator against one vLLM OpenAI-compatible server, three request kinds.

    python loadgen.py --server URL --kind rumble|voxtral|whisper --data WORKLOAD_DIR --levels 1,4,16,64,256
                      --out OUT.json [--duration 30] [--warmup 12] [--procs 2] [--tpw 1.313] [--server-pid PID]
                      [--server-log PATH]

At concurrency C exactly C requests are in flight at all times (C async workers over --procs processes; a worker sends
its next request when the previous one returns). Requests are the concurrency workload's real clips (data/workloads:
400 x 3-6 s, 400 x 10-13 s, 400 x 19-25 s, fixed shuffled order); every body is built before timing; per level a
warm-up then a timed window; throughput counts requests COMPLETING in the window; latency / TTFT are over requests
STARTING in it; server CPU split into API server vs engine core (psutil); client CPU.
  - request kind: client.py (the Rumble model-card chat request, or the OpenAI transcription request for Voxtral /
    Whisper with the model's accuracy cap); every request streams; success needs HTTP 200 + a terminal finish_reason +
    no SSE error.
  - warm-up draws from the workload's own 24 warm-up clips (cycled), never from the measured list, so the measured
    sequence of every model starts at the same place: at level C, global worker g (0..C-1) sends clips g, g+C, g+2C,
    ... of the measured list (C = 1 walks the whole list in order). Requests started in the window are therefore the
    same prefix of the same per-worker sequences for every model; the offered and completed counts per duration
    bucket are published per level.
  - adaptive warm-up / window: max(--warmup, 1.5 x) and max(--duration, 2 x) the request latency estimated from the
    previous (lower) level's throughput, capped at 90 s.
  - GPU memory / utilisation from NVML for this job's device (refused if more than one GPU is visible and
    CUDA_VISIBLE_DEVICES is not a UUID); sampled every 200 ms.
  - each level records its window in epoch seconds (to match vLLM's periodic stat lines in the server log).
  - real-time factor = wall seconds per audio second completed (1 / RTFx); latency p95."""
import argparse
import asyncio
import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import client as XC  # noqa: E402


def _proc_main(conn, p, P, clips, warm, server, kind, tpw, model):
    import aiohttp
    try:
        import uvloop
        uvloop.install()
    except Exception:  # noqa: BLE001
        pass

    def body(c):
        with open(c["path"], "rb") as f:
            wb = f.read()
        if kind == "rumble":
            return XC.rumble_body(wb, c["seconds"], tpw=tpw, model=model, stream=True)
        return XC.transcribe_body(wb, XC.CAPS[kind], model=model, stream=True)
    bodies = [body(c) for c in clips]
    wbodies = [body(c) for c in warm]
    conn.send(("ready", len(bodies)))

    async def level(C, t_go, t_w, t_stop):
        recs = []
        conn_ = aiohttp.TCPConnector(limit=0, force_close=False)
        async with aiohttp.ClientSession(connector=conn_) as sess:
            while time.monotonic() < t_go:
                await asyncio.sleep(0.005)

            async def worker(g):
                wi, k = g, g
                while time.monotonic() < t_stop:
                    if time.monotonic() < t_w:                  # warm-up: own clips, never the measured list
                        c, (b, ct) = warm[wi % len(warm)], wbodies[wi % len(warm)]; wi += C; tag = "warm"
                    else:
                        j = k % len(bodies); k += C
                        c, (b, ct) = clips[j], bodies[j]; tag = "meas"
                    r = await XC.post(sess, server, kind, b, ct, stream=True)
                    r.update(id=c["id"], bucket=c["bucket"], seconds=c["seconds"], phase=tag,
                             t0=r["t_start"], t1=r["t_start"] + r["lat_s"])
                    r.pop("text", None) if not r["ok"] else None
                    recs.append(r)
            await asyncio.gather(*(worker(g) for g in range(p, C, P)))
        return recs

    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            break
        _, C, t_go, t_w, t_stop = msg
        recs = asyncio.run(level(C, t_go, t_w, t_stop)) if any(g % P == p for g in range(C)) else []
        conn.send(("done", recs))


def our_uuid():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if cvd.startswith("GPU-"):
        return cvd, None
    u = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).split()
    if len(u) != 1:
        return None, f"nvidia-smi lists {len(u)} GPUs and CUDA_VISIBLE_DEVICES={cvd!r} is not a UUID: device ambiguous"
    return u[0], None


class NvmlMon:
    """memory used (MiB) and utilisation (%) of OUR device every 200 ms, epoch-stamped."""
    def __init__(self):
        self.rows, self.stop_, self.h = [], False, None
        self.desc = {"cvd": os.environ.get("CUDA_VISIBLE_DEVICES", "")}
        try:
            import pynvml as N
            self.N = N
            N.nvmlInit()
            uuid, err = our_uuid()
            if err:
                raise RuntimeError(err)
            try:
                self.h = N.nvmlDeviceGetHandleByUUID(uuid)
            except Exception:  # noqa: BLE001  (older bindings want bytes)
                self.h = N.nvmlDeviceGetHandleByUUID(uuid.encode())
            nm = N.nvmlDeviceGetName(self.h)
            self.desc.update(uuid=uuid, name=nm.decode() if isinstance(nm, bytes) else nm,
                             total_mib=round(N.nvmlDeviceGetMemoryInfo(self.h).total / 2**20, 1))
        except Exception as e:  # noqa: BLE001
            self.desc["error"] = f"{type(e).__name__}: {e}"
            self.h = None
        self.t = threading.Thread(target=self.run, daemon=True); self.t.start()

    def run(self):
        while not self.stop_ and self.h is not None:
            ts = time.time()
            try:
                mem = self.N.nvmlDeviceGetMemoryInfo(self.h).used / 2**20
            except Exception:  # noqa: BLE001
                mem = None
            try:
                util = float(self.N.nvmlDeviceGetUtilizationRates(self.h).gpu)
            except Exception:  # noqa: BLE001
                util = None
            self.rows.append((ts, mem, util))
            time.sleep(0.2)

    def stop(self):
        self.stop_ = True

    def window(self, w0, w1):
        rr = [r for r in self.rows if w0 <= r[0] <= w1]
        m = [r[1] for r in rr if r[1] is not None]; u = [r[2] for r in rr if r[2] is not None]
        out = {"nvml_samples": len(rr)}
        if m:
            out["mem_used_mib_max"] = round(max(m), 1)
        if u:
            out["gpu_util_mean"] = round(float(np.mean(u)), 1); out["gpu_util_p10"] = round(float(np.percentile(u, 10)), 1)
        return out


def proc_tree(pid):
    import psutil
    try:
        p = psutil.Process(pid)
        return [p] + p.children(recursive=True)
    except Exception:  # noqa: BLE001
        return []


def cpu_snapshot(procs):
    out = {}
    for p in procs:
        try:
            ct = p.cpu_times()
            out[p.pid] = (ct.user + ct.system, " ".join(p.cmdline())[:200] or p.name(), p.name())
        except Exception:  # noqa: BLE001
            pass
    return out


def cpu_groups(s0, s1, dt):
    g = {"engine": 0.0, "api": 0.0, "other": 0.0}
    for pid, (t1, cmd, nm) in s1.items():
        d = (t1 - s0.get(pid, (0.0,))[0]) / dt
        if "EngineCore" in nm or "EngineCore" in cmd:
            g["engine"] += d
        elif "APIServer" in nm or "vllm serve" in cmd or "/vllm serve" in cmd or nm.startswith("vllm") or "api_server" in cmd:
            g["api"] += d
        else:
            g["other"] += d
    return {f"cpu_cores_{k}": round(v, 2) for k, v in g.items()}


def client_cpu(procs):
    import psutil
    tot = 0.0
    for pr in procs:
        try:
            tot += sum(psutil.Process(pr.pid).cpu_times()[:2])
        except Exception:  # noqa: BLE001
            pass
    return tot


def pct(a, q):
    return round(float(np.percentile(a, q)) * 1000, 1) if len(a) else None


def recv(conn, proc, deadline, what):
    while not conn.poll(1.0):
        if not proc.is_alive():
            raise RuntimeError(f"load worker {proc.pid} died while waiting for {what} (exit code {proc.exitcode})")
        if time.monotonic() > deadline:
            raise RuntimeError(f"timeout waiting for {what} from worker {proc.pid}")
    return conn.recv()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--kind", required=True, choices=["rumble", "voxtral", "whisper"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--levels", default="1,4,16,64,256")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--warmup", type=float, default=12.0)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--tpw", type=float, default=1.313)
    ap.add_argument("--model", default="rumble")
    ap.add_argument("--server-pid", type=int, default=0)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    man = json.loads(Path(a.data, "manifest.json").read_text())
    clips = [dict(c, path=str(Path(a.data, "wav", Path(c["path"]).name))) for c in man["clips"]]
    warm = [dict(c, path=str(Path(a.data, "wav", Path(c["path"]).name))) for c in man["warmup"]]
    if a.limit:
        clips = clips[:a.limit]
    P = a.procs
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for p in range(P):
        c1, c2 = ctx.Pipe()
        pr = ctx.Process(target=_proc_main, args=(c2, p, P, clips, warm, a.server, a.kind, a.tpw, a.model), daemon=True)
        pr.start(); c2.close(); pipes.append(c1); procs.append(pr)
    for c, pr in zip(pipes, procs):
        assert recv(c, pr, time.monotonic() + 600, "ready")[0] == "ready"
    gm = NvmlMon()
    res = {"label": a.label, "server": a.server, "kind": a.kind, "stream": True, "procs": P, "duration_s": a.duration,
           "warmup_s": a.warmup, "workload": str(Path(a.data, "manifest.json")), "n_clips": len(clips),
           "n_warmup_clips": len(warm), "server_log": a.server_log, "job": os.environ.get("SLURM_JOB_ID"),
           "cap": (f"ceil({a.tpw} * (4 + 5.025 s))" if a.kind == "rumble" else XC.CAPS[a.kind]), "device": gm.desc,
           "start": time.strftime("%F %T"), "levels": []}
    transcripts = {}
    mean_clip = float(np.mean([c["seconds"] for c in clips]))
    prev_rate = None
    try:
        for C in [int(x) for x in a.levels.split(",")]:
            lat_est = C * mean_clip / prev_rate if prev_rate else 0.0
            warm_s = min(90.0, max(a.warmup, 1.5 * lat_est)); dur = min(90.0, max(a.duration, 2.0 * lat_est))
            now = time.monotonic()
            t_go = now + 1.0; t_w = t_go + warm_s; t_stop = t_w + dur
            epoch_off = time.time() - time.monotonic()
            sp = proc_tree(a.server_pid) if a.server_pid else []
            for c in pipes:
                c.send(("level", C, t_go, t_w, t_stop))
            time.sleep(max(0.0, t_w - time.monotonic()))
            s0 = cpu_snapshot(sp); my0 = client_cpu(procs)
            time.sleep(max(0.0, t_stop - time.monotonic()))
            s1 = cpu_snapshot(sp); my1 = client_cpu(procs)
            recs = []
            for c, pr in zip(pipes, procs):
                m = recv(c, pr, t_stop + 1800, f"level {C} results"); assert m[0] == "done"; recs.extend(m[1])
            t_drained = time.monotonic()
            lv = {"concurrency": C, "window_epoch": [round(t_w + epoch_off, 3), round(t_stop + epoch_off, 3)],
                  "warmup_s": round(warm_s, 1), "window_s": round(dur, 1), "lat_est_s": round(lat_est, 2),
                  "drain_s": round(t_drained - t_stop, 2)}
            win = [r for r in recs if r["ok"] and t_w <= r["t1"] <= t_stop]
            started = [r for r in recs if t_w <= r["t0"] < t_stop]
            errs = [r for r in recs if not r["ok"]]
            lat = np.array([r["t1"] - r["t0"] for r in started if r["ok"]])
            ttft = np.array([r["ttft_s"] for r in started if r["ok"] and r.get("ttft_s") is not None])
            aud = sum(r["seconds"] for r in win)
            lv.update({"completed_in_window": len(win), "completed_warmup_clips_in_window": sum(r["phase"] == "warm" for r in win),
                       "req_per_s": round(len(win) / dur, 2), "audio_s_per_s": round(aud / dur, 1),
                       "rtf": round(dur / aud, 5) if aud else None,
                       "out_tok_per_s": round(sum(r.get("ntok") or 0 for r in win) / dur, 1),
                       "lat_ms_p50": pct(lat, 50), "lat_ms_p90": pct(lat, 90), "lat_ms_p95": pct(lat, 95),
                       "lat_ms_p99": pct(lat, 99), "lat_ms_mean": round(float(lat.mean()) * 1000, 1) if len(lat) else None,
                       "ttft_ms_p50": pct(ttft, 50), "ttft_ms_p95": pct(ttft, 95),
                       "errors": len(errs), "errors_started_in_window": sum(1 for r in started if not r["ok"]),
                       "first_error": errs[0]["err"] if errs else None,
                       "cap_hits": sum(1 for r in win if r.get("finish") == "length"),
                       "n_latency": int(len(lat)),
                       "offered_buckets": dict(Counter(r["bucket"] for r in started)),
                       "completed_buckets": dict(Counter(r["bucket"] for r in win))})
            lv.update(gm.window(t_w + epoch_off, t_stop + epoch_off))
            if sp:
                lv.update(cpu_groups(s0, s1, dur))
            lv["cpu_cores_client"] = round((my1 - my0) / dur, 2)
            for b in ("short", "mid", "long"):
                lb = np.array([r["t1"] - r["t0"] for r in started if r["ok"] and r.get("bucket") == b])
                if len(lb):
                    lv[f"lat_ms_p50_{b}"] = pct(lb, 50); lv[f"lat_ms_p95_{b}"] = pct(lb, 95)
            for r in recs:
                if r["ok"] and r["phase"] == "meas" and r["id"] not in transcripts.setdefault(C, {}):
                    transcripts[C][r["id"]] = r["text"]
            prev_rate = max(prev_rate or 0.0, lv["audio_s_per_s"] or 0.0) or None
            res["levels"].append(lv)
            print(json.dumps({k: lv.get(k) for k in ("concurrency", "req_per_s", "audio_s_per_s", "lat_ms_p50", "lat_ms_p95",
                                                     "ttft_ms_p50", "gpu_util_mean", "mem_used_mib_max", "cpu_cores_api",
                                                     "cpu_cores_engine", "cpu_cores_client", "errors", "cap_hits")}),
                  flush=True)
            Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    except Exception as e:  # noqa: BLE001
        res["fatal"] = f"{type(e).__name__}: {e}"
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print("LOADGEN_FATAL", res["fatal"], flush=True)
        for pr in procs:
            pr.kill()
        sys.exit(3)
    for c in pipes:
        c.send(("stop",))
    gm.stop()
    res["end"] = time.strftime("%F %T")
    res["complete"] = True
    res["transcripts"] = {str(k): v for k, v in transcripts.items()}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("LOADGEN_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
