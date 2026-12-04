"""report_xarch.py XAB_SCORES.json SUMMARY.md [GPU_KEYS]: phone-first tables (<= 4 columns) from the three-model scores (CPU).

Regenerates results/xarch/SUMMARY.md from results/xarch/XAB_SCORES.json (run-folder lists are left out)."""
import json, sys
from pathlib import Path

S = json.load(open(sys.argv[1]))
OUT = Path(sys.argv[2])
LAB = dict(S["labels"]); LAB["R16_b"] = "Rumble bf16 (second job)"
ORDER = ["R16", "R8", "VS16", "VS4", "VSU", "TW", "TC4"]
GL = {"RTX_A6000": "RTX A6000"}
GPUS = [g for g in (sys.argv[3].split(",") if len(sys.argv) > 3 else S.get("gpus", list(GL)))]
L = []
for k, v in (S.get("status") or {}).items():
    L.extend([f"> **Status, {k}:** {v}", ""])


def f(x, n=1):
    return "-" if x is None or x == "" else (f"{x:,.{n}f}" if isinstance(x, (int, float)) else str(x))


def table(head, rows):
    if not rows:
        return
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "---|" * len(head))
    for r in rows:
        L.append("| " + " | ".join(str(c) for c in r) + " |")
    L.append("")


def lat_section(gk):
    lat = S["latency"]
    for base, what in (("lat600", "speed-harness workload, 600 clips (200 each of 3-6 s, 10-13 s, 20-25 s)"),
                       ("mix200", "accuracy mix, 200 mixed_panel clips (mean 7.5 s)")):
        A, dirs, anchors, notes = {}, [], [], []
        if base == "lat600":
            for sub in ("lat600", "lat600a", "lat600b"):    # split jobs: Rumble bf16 in both; ratios within each
                c = lat.get(f"{sub}|{gk}")
                if c:
                    dirs.append(c["dir"])
                    for m, v in c["arms"].items():
                        A[m if m not in A else m + "_b"] = v
        else:
            for sub in ("mix200", "mix200a", "mix200b"):
                c = lat.get(f"{sub}|{gk}")
                if c:
                    dirs.append(c["dir"])
                    for m, v in c["arms"].items():
                        A[m if m not in A else m + "_b"] = v
        jobs = {k.split("|")[0].split("m-", 1)[1]: v for k, v in lat.items() if k.startswith(base + "m-") and k.endswith("|" + gk)}
        for arm, c in jobs.items():
            dirs.append(c["dir"])
            if arm in c["arms"]:
                A[arm] = c["arms"][arm]
            if arm != "R16" and "R16" in c["arms"]:
                anchors.append(c["arms"]["R16"]["mean_ms"])
        if not A:
            continue
        L.append(f"### Batch-1 latency: {what}")
        L.append("")
        ORD = [m for m in ORDER[:5] + ["R16_b"] + ORDER[5:] if m in A]
        rows = []
        for m in ORD:
            a = A[m]
            x = "1" if m in ("R16", "R16_b") else (f"{a['x_R16']:.2f} [{a['x_R16_ci95'][0]:.2f}, {a['x_R16_ci95'][1]:.2f}]" if "x_R16" in a else "-")
            rows.append([LAB[m], f(a["mean_ms"]), f"{f(a['p50_ms'], 0)} / {f(a['p95_ms'], 0)}", x])
        table(["model", "ms/clip", "p50 / p95", "x Rumble bf16 [95 %]"], rows)
        if base == "lat600":
            table(["model", "3-6 s", "10-13 s", "20-25 s"],
                  [[LAB[m], f(A[m].get("mean_ms_short")), f(A[m].get("mean_ms_mid")), f(A[m].get("mean_ms_long"))] for m in ORD])
        else:
            table(["model", "WER, view D", "tokens/clip", "cap hits/run"],
                  [[LAB[m], f(A[m].get("wer_viewD_first_run"), 2), f(A[m]["tok_per_clip"]), f(A[m]["cap_hits_per_run"])] for m in ORD])
        if "R16_b" in A:
            notes.append("Two ABBA jobs (Rumble bf16 in both); each ratio is against the Rumble bf16 runs of its own job.")
        if anchors:
            notes.append(f"One model per job, each ABBA against Rumble bf16 on the same GPU; Rumble bf16 in those jobs "
                         f"{min(anchors):.1f}-{max(anchors):.1f} ms/clip ({len(anchors)} jobs).")
        notes.append("Runs per arm: " + ", ".join(f"{m} {A[m]['runs']}" for m in ORD) + ".")
        if base == "lat600" or base == "mix200":
            notes.append("Ratio intervals: 95 % t-interval over the (job, block) pairs of the arm and Rumble bf16.")
        L.extend(notes); L.append("")


def conc_section(gk):
    C = S["concurrency"].get(gk)
    if not C or not C["arms"]:
        return
    lv = C["arms"]
    arms = [m for m in ORDER if m in lv]
    Ns = sorted({int(n) for m in arms for n in lv[m]})

    def d(m, n):
        return lv[m].get(str(n)) or lv[m].get(n) or {}

    def mark(x, dd):
        e = dd.get("errors") or 0
        return f(x) + (f" ({e} err)" if e else "")
    L.extend(["### Concurrency: throughput, audio seconds per second (vLLM OpenAI server, closed loop, real clips)", ""])
    for chunk in (Ns[:3], Ns[3:]):
        table(["model"] + [f"N={n}" for n in chunk], [[LAB[m]] + [mark(d(m, n).get("audio_s_per_s"), d(m, n)) for n in chunk] for m in arms])
    L.extend(["### Concurrency: per-request latency p50 / p95, ms", ""])
    for chunk in (Ns[:3], Ns[3:]):
        table(["model"] + [f"N={n}" for n in chunk],
              [[LAB[m]] + [f"{f(d(m, n).get('lat_ms_p50'), 0)} / {f(d(m, n).get('lat_ms_p95'), 0)}" for n in chunk] for m in arms])
    rows = []
    for m in arms:
        best = max(Ns, key=lambda n: d(m, n).get("audio_s_per_s") or 0)
        b = d(m, best)
        rows.append([LAB[m], f(b.get("audio_s_per_s")), best, f(b.get("rtf"), 4)])
    L.extend(["### Concurrency: peak (RTF = wall seconds per audio second)", ""])
    table(["model", "peak audio s/s", "at N", "RTF"], rows)
    L.extend(["### GPU memory per level (MiB used on the device, max over sessions)", ""])
    for chunk in (Ns[:3], Ns[3:]):
        table(["model"] + [f"N={n}" for n in chunk], [[LAB[m]] + [f(d(m, n).get("mem_used_mib_max"), 0) for n in chunk] for m in arms])
    an = C.get("anchor", {})
    if an:
        rows = []
        for m in arms:
            if m in an:
                bm = max(Ns, key=lambda n: d(m, n).get("audio_s_per_s") or 0)
                ba = max(an[m], key=lambda n: (an[m][n].get("audio_s_per_s") or 0))
                pa, pb = d(m, bm).get("audio_s_per_s"), an[m][ba].get("audio_s_per_s")
                rows.append([LAB[m], f(pa), f(pb), f(pa / pb, 2) if pa and pb else "-"])
        L.extend(["### Peak throughput vs a Rumble bf16 session on the same host (anchor)", ""])
        table(["model", "peak audio s/s", "Rumble bf16 same host", "ratio"], rows)
    wrows = []
    for m in arms:
        sv = C["server"].get(m, {})
        s1 = sv.get("1") or sv.get(1) or (next(iter(sv.values())) if sv else {})
        wrows.append([LAB[m], f(s1.get("weights_gib"), 2), f(s1.get("kv_pool_gib"), 1), f(s1.get("kv_tokens"), 0)])
    L.extend(["### Weights and KV cache (vLLM log)", ""])
    table(["model", "weights GiB", "KV cache limit GiB", "KV tokens"], wrows)
    L.append("vLLM 0.34 grows its KV cache on demand up to the limit (extensible KV cache), so the device memory per level "
             "above tracks load; its periodic KV-usage log line is not written with 2 API servers.")
    tot_err = {m: sum((d(m, n).get("errors") or 0) for n in Ns) for m in arms}
    caps = {m: sum((d(m, n).get("cap_hits") or 0) for n in Ns) for m in arms}
    reps = {m: min((d(m, n).get("reps") or 0) for n in Ns) for m in arms}
    L.append("Sessions per model: " + ", ".join(f"{m} {reps[m]}" for m in arms) + "; request errors: " +
             ", ".join(f"{m} {tot_err[m]}" for m in arms) + "; cap hits in windows: " + ", ".join(f"{m} {caps[m]}" for m in arms) + ".")
    L.append("")


def lf_section(gk):
    LF = {k.split("|")[1]: v for k, v in S.get("longform", {}).items() if k.startswith(gk + "|") and k.endswith("|r1")}
    LF2 = {k.split("|")[1]: v for k, v in S.get("longform", {}).items() if k.startswith(gk + "|") and k.endswith("|r2")}
    if not LF:
        return
    arms = [m for m in ORDER if m in LF]
    L.extend(["### Long audio: 4 audiobook recordings, 3.87 h (identical VAD pieces <= 25 s for every model)", ""])
    rows = []
    for m in arms:
        e = LF[m]
        w = f(e.get("wall_s"), 0) + (f" [{f(LF2[m].get('wall_s'), 0)}]" if m in LF2 and LF2[m].get("timed") else "")
        rows.append([LAB[m], w if e.get("timed") else "not timed", f(e.get("rtf"), 4), f"{e['wer']:.2f} / {e['cer']:.2f}"])
    table(["model", "wall s [session 2]", "RTF", "WER / CER"], rows)
    lg = next((LF[m]["longest"] for m in arms if LF[m].get("longest")), None)
    if lg:
        L.extend([f"### One long file: the longest recording ({lg['recording']}, {lg['audio_s'] / 60:.1f} min), end to end", ""])
        table(["model", "wall s", "RTF", "WER / cap hits / loops"],
              [[LAB[m], f(LF[m]["longest"]["wall_s"], 1), f(LF[m]["longest"]["rtf"], 4),
                f"{LF[m]['longest']['wer']:.2f} / {LF[m]['longest']['cap_hits']} / {LF[m]['longest']['loop_runs_ge4']}"]
               for m in arms if LF[m].get("longest")])
    L.append("vLLM models: one server, 64 pieces in flight, streamed requests; Whisper CT2 b4: faster-whisper in-process, "
             "pieces one after another (no server), its VAD on the CPU, cap hits = token count >= 444 (estimate). "
             "Totals over the 4 recordings: cap hits " + ", ".join(f"{m} {LF[m]['cap_hits']}" for m in arms) +
             "; loop runs >= 4: " + ", ".join(f"{m} {LF[m]['loop_runs_ge4']}" for m in arms) + ".")
    L.append("")


def settings_section(gk):
    rows, seen = [], set()
    for k, c in S["latency"].items():
        if not k.endswith("|" + gk):
            continue
        for m, a in c["arms"].items():
            if m in seen:
                continue
            seen.add(m)
            e = a.get("engine") or {}
            kw = e.get("engine_kwargs") or {}
            eng = e.get("vllm") and f"vLLM {e['vllm']}" or f"CT2 {e.get('ctranslate2')} beam {e.get('beam')}"
            rows.append([m, eng, f"{kw.get('gpu_memory_utilization', '-')} / {kw.get('max_model_len', '-')}", e.get("cap_rule") or "-"])
    rows.sort(key=lambda r: ORDER.index(r[0]) if r[0] in ORDER else 9)
    L.extend(["### Effective settings (batch-1 runs)", ""])
    table(["arm", "engine", "gpu util / max len", "token cap"], [[LAB.get(r[0], r[0])] + r[1:] for r in rows])
    C = S["concurrency"].get(gk)
    if C:
        rows = []
        for m in ORDER:
            sv = C["server"].get(m)
            if sv:
                s1 = sv.get("1") or sv.get(1) or next(iter(sv.values()))
                rows.append([LAB[m], s1.get("vllm") or "-", "; ".join(s1.get("kernel_lines") or [])[:110] or "-",
                             (s1.get("device") or {}).get("name", "-")])
        L.extend(["### Server sessions: engine, quantisation kernels, device", ""])
        table(["model", "vLLM", "kernel lines", "device"], rows)


for gk in GPUS:
    L.extend([f"## {GL.get(gk, gk)}", ""])
    lat_section(gk); conc_section(gk); lf_section(gk); settings_section(gk)
if "RTX_A6000" in GPUS:
    L.extend(["## Accuracy, RTX A6000 (existing full-set decodes; view D, frozen scorer)", ""])
    H = S.get("accuracy_a6000", {})
    sets = list(H)
    for chunk in (sets[:2], sets[2:]):
        rows = []
        for m in ORDER:
            cells = [(f"{H[s]['models'][m]['wer']:.2f} / {H[s]['models'][m]['cer']:.2f}" if m in H[s]["models"] else "-") for s in chunk]
            if any(c != "-" for c in cells):
                rows.append([LAB[m]] + cells)
        table(["model"] + [f"{s} (n={H[s]['n']:,}) WER / CER" for s in chunk], rows)
    for s in sets:
        rows = [[LAB[k.split("-")[0]], f"{d['wer']:+.2f} [{d['wer_ci95'][0]:+.2f}, {d['wer_ci95'][1]:+.2f}]", f"{d['cer']:+.2f}"]
                for k, d in H[s]["diffs"].items()]
        if rows:
            L.append(f"{s}: WER minus Rumble bf16")
            table(["model", "dWER [95 %]", "dCER"], rows)
    NS = S.get("nospeech_a6000", {})
    table(["model", "no-speech non-empty", "of", "decode failures"],
          [[LAB[m], f"{NS[m]['nonempty']} ({NS[m]['nonempty_pct']:.1f} %)", NS[m]["n"], NS[m]["failures"]] for m in ORDER if m in NS])
    LFA = {k.split("|")[1]: v for k, v in S.get("longform", {}).items() if k.startswith("A6000_existing|")}
    table(["model", "long-form WER (existing A6000 decode)", "CER", "cap hits"],
          [[LAB[m], f(LFA[m]["wer"], 2), f(LFA[m]["cer"], 2), LFA[m]["cap_hits"]] for m in ORDER if m in LFA])
for gk in GPUS:
    D = S.get("drift", {}).get(gk)
    if not D:
        continue
    L.extend([f"## Drift check, {GL.get(gk, gk)}: fixed 300-clip subset vs the existing A6000 decodes", ""])
    table(["model", "WER here / A6000", "identical text %", "WER vs A6000 text"],
          [[LAB[m] + (f" ({e['n_vs_a6000']} clips)" if e.get("n_vs_a6000") != 300 else ""),
            f"{f(e.get('wer_same_clips'), 2)} / {f(e.get('a6000_wer_same_clips'), 2)}", f(e.get("exact_pct"), 1),
            f(e.get("wer_vs_a6000_text"), 2)] for m, e in sorted(D["models"].items(), key=lambda kv: ORDER.index(kv[0]))])
    L.append("WER on the clips that have an existing A6000 decode (Whisper CT2 b4 has none for the mixed_panel part). "
             "Identical = same raw transcript string; WER vs A6000 text = this GPU's view-D text scored against the A6000 view-D text.")
    L.append("")
SZ = S.get("size_bytes", {})
table(["model", "file on disk, GB", "", ""], [[LAB[m], f(SZ[m] / 1e9, 2) if isinstance(SZ[m], (int, float)) else SZ[m], "", ""]
                                               for m in ORDER if m in SZ])
if S.get("notes") or S.get("missing") or S.get("incomplete"):
    L.extend(["Notes: " + "; ".join(S.get("notes", []) + S.get("missing", []) + S.get("incomplete", [])), ""])
OUT.write_text("\n".join(L))
print("wrote", OUT)
