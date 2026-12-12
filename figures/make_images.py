"""Share images: Rumble-2-Flash-bn vs Voxtral-Mini-Slim-bn vs Tugstugi Whisper-medium, all on a single NVIDIA GPU.
    cd figures && python check_layout.py && python make_images.py      # -> png/*.png, *@2x.png, *.svg, *.pdf
Every number is typed into DATA / BEST below and traced to its source file in JUSTIFICATION.md (accuracy and batch-1
latency: results/xarch/; serving: results/serving/like_for_like.json and best_per_model.json; two-model details:
results/rumble_vs_whisper/). Phone-first portrait, 1080 px wide (PNG), plus 2160 px PNG, SVG and PDF.
Palette: blue / orange / aqua, validated with the dataviz validator (all-pairs, light): worst CVD dE 12.6, worst
normal-vision dE 23.0; orange and aqua sit below 3:1 on white, so every mark carries a visible value label.
Layout is a vertical flow: each block knows its height, the figure height is the sum (no overlaps by construction)."""
import os
import re
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle, PathPatch
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "png")
os.makedirs(OUT, exist_ok=True)
W_IN, DPI = 5.4, 200  # 1080 px wide
PT = 1 / 72

CANVAS, CARD, INK, INK2, MUTED, GRID, TINT = "#f3f4f6", "#ffffff", "#191919", "#374151", "#4b5563", "#e5e7eb", "#eaf2fc"
C = {"R": "#257de0", "V": "#f47230", "W": "#00b894", "V4": "#b9450f"}
NAME = {"R": "Rumble-2-Flash-bn", "V": "Voxtral-Mini-Slim-bn", "W": "Tugstugi Whisper-medium"}
SHORT = {"R": "Rumble", "V": "Slim Voxtral", "W": "Whisper"}
ORDER = ["R", "V", "W"]
GPUS = [("gpu", "One NVIDIA GPU", "exact configuration not disclosed because of infrastructure constraints")]
KICKER = "BENGALI SPEECH-TO-TEXT · 3-MODEL BENCHMARK · ONE NVIDIA GPU"
HW = "a single NVIDIA GPU (exact configuration not disclosed because of infrastructure constraints)"
FAIR = "Same engine (vLLM 0.34) · greedy · 16-bit · same audio & scorer"
CREDIT = ("Models (Hugging Face): ehzawad/Rumble-2-Flash-bn, ehzawad/Voxtral-Mini-Slim-bn, "
          "bengaliAI/tugstugi_bengaliai-asr_whisper-medium.")
FAIR_T = "Same engine (vLLM 0.34) · greedy · 16-bit · same audio"  # timing images: no scorer involved

FS = dict(kicker=9.0, title=21, sub=11.2, legend=10.0, fair=9.8, take=11.4, head=12.4, cardsub=10.0, note=10.2,
          tick=10.0, value=11.0, foot=9.4)
KICK = "#1d4ed8"  # darker blue for small text (contrast >= 6:1 on the canvas)
PROVISIONAL = False  # True marks the serving numbers as provisional on images 3-5 (not the case now)
LONG_TAKEAWAY = "Rumble transcribes 3.87 h of audiobooks in 15.8 s (about 880x faster than real time); Slim Voxtral needs 35.8 s and Whisper 47.5 s."
LOAD_TAKEAWAY = ("With 256 users at once Rumble moves 4.5x more audio per second than Slim Voxtral and 4.7x "
                 "more than Whisper. Slim Voxtral leads Whisper at every load.")

DATA = {
    "acc": [("Google SVQ test, Bengali", "5,300 clips · clean, background talk, media noise, traffic (BD) + clean (IN)",
             {"R": 16.97, "V": 16.44, "W": 18.25},
             "Slim Voxtral 0.5 better than Rumble (95 % CI 0.2–0.8) · Whisper 1.3 worse (CI 0.8–1.8)"),
            ("Code-mixed Bengali + English", "1,301 clips · SPRING-INX Bengali (SPRING Lab, IIT Madras)",
             {"R": 26.85, "V": 26.16, "W": 33.30},
             "Slim Voxtral 0.7 better than Rumble (95 % CI 0.2–1.1) · Whisper 6.5 worse (CI 5.3–7.6)"),
            ("Long audio", "4 audiobook readings, 3.87 h total, split at pauses into pieces of up to 25 s",
             {"R": 20.01, "V": 18.62, "W": 20.38},
             "Rough guide only: 4 recordings, book text as the reference. Rumble and Whisper are within noise of each other "
             "here (+0.28, 95 % CI −0.32 to +0.75).")],
    "nospeech": {"R": 0, "V": 0, "W": 1099},
    "lat": {"gpu": {"R": [42.8, 70.0, 130.9], "V": [94.7, 157.7, 295.5], "W": [145.6, 279.3, 432.3]}},
    "lat_mean": {"gpu": {"R": 81.2, "V": 182.6, "W": 285.7}},
    "lat_ratio": {"gpu": {"V": 2.25, "W": 3.50}},  # paired vs same-job Rumble runs
    "N": [1, 4, 16, 64, 256],
    # corrected like-for-like (one job, 2 sessions each, --max-num-batched-tokens 8192, direct audio decoding)
    "thr": {"gpu": {"R": [160.3, 406.4, 856.4, 1319.3, 1497.5], "V": [71.2, 164.7, 253.1, 291.4, 329.6],
                      "W": [43.4, 117.0, 206.2, 281.9, 321.1]}},
    "p50_256": {"gpu": {"R": 1.9, "V": 6.2, "W": 7.4}},
    "p95_256": {"gpu": {"R": 3.7, "V": 20.2, "W": 19.2}},
    "long": {"gpu": {"R": 15.8, "V": 35.8, "W": 47.5}},
}

ENGINE_NOTE = ("• Other engines, same GPU vs vLLM in the same job: Whisper on TensorRT-LLM ties on a single clip "
               "(283 vs 284 ms, same accuracy) and is 3-12 % faster at 8-128 requests in-process but 2 % slower when "
               "saturated, and it has no transcription server; transformers 1.55x slower, faster-whisper 1.8x. Slim "
               "Voxtral on transformers 1.85x slower; Rumble on SGLang 1.54x, transformers 1.8x. vLLM stays the pick.")
BEST = {  # "each at its best" track: one GPU, the same CPU and RAM for every arm, 2 runs each
    "N": [1, 4, 16, 64, 256],
    "arms": [
        ("R", "ehzawad/Rumble-2-Flash-bn", "16-bit, 4 API servers", [162.6, 417.5, 882.8, 1461.7, 1922.2], 66, 14.8, False),
        ("V", "ehzawad/Voxtral-Mini-Slim-bn", "16-bit", [72.3, 166.0, 254.3, 300.1, 331.2], 146, 38.0, False),
        ("V4", "ehzawad/Voxtral-Mini-Slim-bn-NVFP4", "4-bit build (NVFP4)", [120.8, 216.7, 283.2, 292.9, 316.9], 92, 38.7, False),
        ("W", "bengaliAI/tugstugi_bengaliai-asr_whisper-medium", "Whisper-medium (Tugstugi), vLLM, batch budget 8,192", [44.9, 118.0, 211.7, 278.6, 311.6], 242, 46.8, False),
    ],
}


def style():
    plt.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42, "svg.hashsalt": "bench", "pdf.compression": 9,
                         "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "figure.facecolor": CANVAS, "savefig.facecolor": CANVAS,
                         "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "xtick.major.size": 0,
                         "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 6})


def wrap(text, fs, width_frac, bold=False):
    chars = int(width_frac * W_IN * 72 / ((0.60 if bold else 0.53) * fs))
    return textwrap.wrap(text, chars, break_on_hyphens=False, break_long_words=False)


def lh(fs):
    return fs * 1.38 * PT


class Flow:
    """Blocks with known heights (inches) drawn top to bottom; figure height = sum."""

    def __init__(self):
        self.ops = []

    def add(self, h, fn=None):
        self.ops.append((h, fn))

    def gap(self, h):
        self.add(h)

    def text(self, s, fs, color=INK, weight="normal", x=0.05, width=0.90):
        lines = wrap(s, fs, width, bold=(weight == "bold"))

        def fn(fig, y, H):
            for i, ln in enumerate(lines):
                fig.text(x, 1 - (y + (i + 0.78) * lh(fs)) / H, ln, fontsize=fs, color=color, weight=weight, va="baseline")
        self.add(len(lines) * lh(fs), fn)

    def card_begin(self, tint=CARD, pad=0.16):
        self.ops.append(("CARD_BEGIN", tint))
        self.gap(pad)

    def card_end(self, pad=0.16):
        self.gap(pad)
        self.ops.append(("CARD_END", None))

    def render(self, name, top=0.28, bottom=0.26, height=None):
        H = top + bottom + sum(h for h, _ in self.ops if not isinstance(h, str))
        if height is not None:
            if H > height + 1e-6:
                raise SystemExit(f"{name}: content {H:.2f} in exceeds fixed height {height:.2f} in")
            bottom += height - H
            H = height
        fig = plt.figure(figsize=(W_IN, H), dpi=DPI)
        y = top
        stack = []
        for h, fn in self.ops:
            if h == "CARD_BEGIN":
                stack.append((y, fn))
                continue
            if h == "CARD_END":
                y0, tint = stack.pop()
                fig.add_artist(FancyBboxPatch((0.035, 1 - y / H), 0.93, (y - y0) / H, transform=fig.transFigure,
                                              boxstyle="round,pad=0,rounding_size=0.025", fc=tint, ec=GRID, lw=0.7,
                                              mutation_aspect=W_IN / H, zorder=-5))
                continue
            if fn:
                fn(fig, y, H)
            y += h
        base = os.path.join(OUT, os.path.splitext(name)[0])
        fig.savefig(base + ".png", format="png", dpi=DPI, pil_kwargs={"compress_level": png_level(base + ".png")})   # 1080 px wide
        fig.savefig(base + "@2x.png", format="png", dpi=DPI * 2, pil_kwargs={"compress_level": png_level(base + "@2x.png")})   # 2160 px
        fig.savefig(base + ".svg", format="svg", metadata={"Date": None})   # vector, text as outlines; no date, so reruns match
        with plt.rc_context({"pdf.compression": png_level(base + ".pdf")}):
            fig.savefig(base + ".pdf", format="pdf", metadata={"CreationDate": None})   # vector, fonts embedded; no date
        plt.close(fig)
        print(base, f"{H:.2f} in")


# zlib level per PNG / PDF file (default 9). Every level is lossless (same pixels); the levels are fixed so that reruns
# are byte-identical, and were picked once so that no file's compressed bytes happen to spell a word on the
# repository's leak-check list.
PNG_LEVEL = {"1_accuracy.png": 7, "4_long_audio.png": 8, "5_summary.png": 8, "5_summary@2x.png": 8,
             "6_each_at_its_best.png": 8, "6_each_at_its_best@2x.png": 8, "0_overview_iphone.pdf": 7,
             "3_many_requests.pdf": 7}


def png_level(path):
    return PNG_LEVEL.get(os.path.basename(path), 9)


def header(F, title, subtitle, takeaway_lead, takeaway, legend=True, fair=None):
    F.text(KICKER, FS["kicker"], KICK, "bold")
    F.gap(0.06)
    F.text(title, FS["title"], INK, "bold")
    F.gap(0.05)
    F.text(subtitle, FS["sub"], INK2)
    F.gap(0.14)
    if legend:
        cw = 0.0131 * FS["legend"] / 9.0  # figure fraction per character
        rows, cur, x = [], [], 0.05
        for k in ORDER:
            w = 0.064 + cw * len(NAME[k])
            if cur and x + w > 0.95:
                rows.append(cur)
                cur, x = [], 0.05
            cur.append((k, x, w))
            x += w + 0.012
        rows.append(cur)
        for row in rows:
            def pills(fig, y, H, row=row):
                for k, x, w in row:
                    fig.add_artist(FancyBboxPatch((x, 1 - (y + 0.27) / H), w, 0.27 / H, transform=fig.transFigure,
                                                  boxstyle="round,pad=0,rounding_size=0.02", fc=CARD, ec=GRID, lw=0.8,
                                                  mutation_aspect=W_IN / H))
                    fig.add_artist(Line2D([x + 0.024], [1 - (y + 0.135) / H], marker="o", ms=7.5, color=C[k], mew=0,
                                          transform=fig.transFigure))
                    fig.text(x + 0.044, 1 - (y + 0.135) / H, NAME[k], fontsize=FS["legend"], color=INK, va="center")
            F.add(0.27, pills)
            F.gap(0.08)
        F.gap(0.02)

    F.text("✓  " + (fair or FAIR), FS["fair"], "#0f766e", "bold")
    F.gap(0.14)
    if takeaway:
        lines = wrap(takeaway_lead + " " + takeaway, FS["take"], 0.84, bold=True)
        bh = 0.24 + len(lines) * lh(FS["take"])

        def box(fig, y, H):
            fig.add_artist(FancyBboxPatch((0.05, 1 - (y + bh) / H), 0.90, bh / H, transform=fig.transFigure,
                                          boxstyle="round,pad=0,rounding_size=0.018", fc=TINT, ec="none",
                                          mutation_aspect=W_IN / H))
            fig.add_artist(Rectangle((0.05, 1 - (y + bh) / H), 0.008, bh / H, transform=fig.transFigure, fc=C["R"],
                                   ec="none", lw=0))
            for i, ln in enumerate(lines):
                fig.text(0.078, 1 - (y + 0.12 + (i + 0.78) * lh(FS["take"])) / H, ln, fontsize=FS["take"], color=INK,
                         weight="bold", va="baseline")
        F.add(bh, box)
        F.gap(0.16)


def footer(F, extra=None):
    F.gap(0.06)
    for e in (extra or []):
        F.text(e, FS["foot"], INK2)
        F.gap(0.04)
    F.text(CREDIT, FS["foot"], MUTED)


def chart(F, h, draw, left=0.24, width=0.68, below=0.26):
    """Axes of height h plus `below` inches reserved for tick labels / axis label under it."""
    def fn(fig, y, H):
        ax = fig.add_axes([left, 1 - (y + h) / H, width, h / H])
        ax.set_facecolor("none")
        draw(ax)
    F.add(h + below, fn)


def round_bar(ax, x0, y0, w, h, color, horizontal=True, r_px=5.0):
    bb = ax.get_window_extent()
    ppx = bb.width / (ax.get_xlim()[1] - ax.get_xlim()[0])
    ppy = bb.height / (ax.get_ylim()[1] - ax.get_ylim()[0])
    rp = r_px * DPI / 100
    rx, ry = min(rp / ppx, w / 2), min(rp / ppy, h / 2)
    x1, y1 = x0 + w, y0 + h
    if horizontal:
        v = [(x0, y0), (x1 - rx, y0), (x1, y0), (x1, y0 + ry), (x1, y1 - ry), (x1, y1), (x1 - rx, y1), (x0, y1), (x0, y0)]
    else:
        v = [(x0, y0), (x0, y1 - ry), (x0, y1), (x0 + rx, y1), (x1 - rx, y1), (x1, y1), (x1, y1 - ry), (x1, y0), (x0, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO,
             Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, codes), fc=color, ec="none", lw=0))


def spread(vals, gap):
    idx = sorted(range(len(vals)), key=lambda i: vals[i])
    pos = [vals[i] for i in idx]
    for j in range(1, len(pos)):
        pos[j] = max(pos[j], pos[j - 1] + gap)
    out = [0.0] * len(vals)
    for j, i in enumerate(idx):
        out[i] = pos[j]
    return out


def tidy(ax, grid_axis):
    ax.grid(axis=grid_axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(grid_axis == "y")


def hbars(vals, xmax, ticks, fmt, extra=None, bold_best=True):
    best = min(vals.values()) if bold_best else None

    def draw(ax):
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, 2.6)
        for y, k in zip([2, 1, 0], ORDER):
            round_bar(ax, 0, y - 0.29, vals[k], 0.58, C[k])
            ax.text(vals[k] + xmax * 0.015, y, fmt(vals[k]), va="center", fontsize=FS["value"], color=INK,
                    weight="bold" if vals[k] == best else "normal", bbox=dict(fc=CARD, ec="none", pad=1.0))
            if extra:  # placed in points after the value label, so it can never collide with it
                ax.annotate(extra[k], xy=(vals[k] + xmax * 0.015, y), xytext=(0.66 * FS["value"] * len(fmt(vals[k])) + 7, 0),
                            textcoords="offset points", va="center", fontsize=FS["note"] - 0.6, color=INK2,
                            annotation_clip=False, bbox=dict(fc=CARD, ec="none", pad=1.0))
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels([SHORT[k] for k in ORDER], fontsize=FS["tick"] + 0.6, color=INK)
        ax.set_xticks(ticks)
        tidy(ax, "x")
    return draw


def card_head(F, title, sub=None):
    F.text(title, FS["head"], INK, "bold", x=0.075, width=0.86)
    if sub:
        F.gap(0.03)
        F.text(sub, FS["cardsub"], MUTED, x=0.075, width=0.86)
    F.gap(0.10)


def card_note(F, s, color=INK2, weight="normal"):
    F.text(s, FS["note"], color, weight, x=0.075, width=0.86)


def gpu_sub(gsub, key):
    if key == "gpu" and PROVISIONAL:
        return gsub + " · PROVISIONAL: being re-measured"
    return gsub


def img_accuracy():
    F = Flow()
    header(F, "Accuracy on three test sets", "Word error rate (WER, %): lower is better. Measured on one NVIDIA GPU.",
           "Accuracy:", "Slim Voxtral is 0.5–0.7 WER points better than Rumble on SVQ and code-mixed speech (small but "
           "significant), with about 4.3x the parameters. Whisper is 1.3 points worse on SVQ and 6.5 worse on code-mixed.")
    subs = ["5,300 clips · clean, background talk, media noise, traffic (Bangladesh) + clean (India)",
            "1,301 clips · SPRING-INX Bengali (SPRING Lab, IIT Madras)",
            "4 Bengali audiobook readings (Tagore, Bibhutibhushan), 3.87 h in total, split at pauses into pieces of up to 25 s"]
    notes = ["Slim Voxtral 0.5 better than Rumble (95 % CI 0.2–0.8) · Whisper 1.3 worse (CI 0.8–1.8)",
             "Slim Voxtral 0.7 better than Rumble (95 % CI 0.2–1.1) · Whisper 6.5 worse (CI 5.3–7.6)",
             "Rough guide: 4 recordings, book text as the reference. In a separate paired run (Rumble 20.10, "
             "Whisper 20.38) their difference was not significant (95 % CI −0.32 to +0.75)."]
    for (title, _, vals, _), sub, note in zip(DATA["acc"], subs, notes):
        F.card_begin()
        card_head(F, title, sub)
        chart(F, 1.10, hbars(vals, 37, [0, 10, 20, 30], lambda v: f"{v:.2f}", bold_best=(title != "Long audio")),
              left=0.25, width=0.66, below=0.30)
        F.gap(0.06)
        card_note(F, note)
        F.card_end()
        F.gap(0.14)
    footer(F, ["Same frozen Bengali normaliser and repeat-collapse for every model. No-speech test and fairness "
               "notes: next image."])
    F.render("1_accuracy.png")


def img_nospeech():
    F = Flow()
    header(F, "No-speech test and fairness notes",
           "Does the model invent words when nobody speaks? 1,099 clips with no speech, measured on one NVIDIA GPU.",
           "No speech:", "Rumble and Slim Voxtral wrote nothing on all 1,099 no-speech clips; Whisper wrote words on "
           "every one.")
    F.card_begin()
    card_head(F, "No-speech test", "No-speech clips where the model wrote words (out of 1,099) · lower is better")

    def big(fig, y, H):
        for j, k in enumerate(ORDER):
            v = DATA["nospeech"][k]
            x = 0.075 + j * 0.295
            fig.text(x, 1 - (y + 0.44) / H, f"{100 * v / 1099:.0f} %", fontsize=26, weight="bold",
                     color=INK, va="baseline")
            fig.add_artist(Line2D([x + 0.009], [1 - (y + 0.68) / H], marker="o", ms=8, color=C[k], mew=0,
                                  transform=fig.transFigure))
            fig.text(x + 0.032, 1 - (y + 0.68) / H, f"{SHORT[k]} ({v:,})", fontsize=FS["note"], color=INK2, va="center")
    F.add(0.82, big)
    F.gap(0.06)
    card_note(F, "Model alone, no voice-activity filter in front. Whisper's own no-speech gate (faster-whisper "
                 "default) also let all 1,099 through: its no-speech probability was 0.00 on every clip.")
    F.card_end()
    F.gap(0.14)
    F.card_begin(tint="#f9fafb")
    card_head(F, "Fairness notes")
    for s in ["• Greedy decoding does not handicap Whisper here: with beam search 4 (faster-whisper) its WER differs by "
              "0.01, 0.37 and 0.11 points on these three sets.",
              "• Not shown: Kaggle validation (Common Voice read speech). Greedy Whisper scored about 0.4 WER lower "
              "than Rumble (1,418 clips); the 95 % interval includes zero. Slim Voxtral was not measured there.",
              "• Same frozen Bengali normaliser for every model (numbers as words). Rumble and Whisper wrote no "
              "digits."]:
        card_note(F, s)
        F.gap(0.06)
    F.card_end()
    footer(F)
    F.render("1b_no_speech_fairness.png")


def img_latency():
    F = Flow()
    header(F, "Speed: one clip at a time",
           "Time to transcribe one clip with nothing else running (ms), vLLM in-process, one NVIDIA GPU. Lower is "
           "better. 600 clips: 200 each of 3–6 s, 10–13 s and 20–25 s.",
           "Speed:", "Rumble had the lowest average time in every clip-length group. On average Slim Voxtral took "
           "2.25x and Whisper 3.50x as long per clip (paired runs).", fair=FAIR_T)
    F.text("Why: Whisper and Voxtral pad every piece to a 30-s audio window by design, and Whisper writes about "
           "2.6x more tokens per clip on this set (90 vs 34); Rumble processes only the real audio.", FS["note"], INK2)
    F.gap(0.06)
    F.text("Whisper runs on its fastest engine we tested: in one paired run, vLLM took 285 ms per clip vs "
           "faster-whisper 504 ms (greedy) and 655 ms (beam 4).", FS["note"], INK2)
    F.gap(0.16)
    buckets = ["3–6 s clips", "10–13 s clips", "20–25 s clips"]
    for key, gname, gsub in GPUS:
        mm = DATA["lat_mean"][key]
        r = DATA["lat_ratio"][key]
        F.card_begin()
        card_head(F, gname, gsub)
        card_note(F, f"Average of 600 clips: Rumble {mm['R']:.0f} ms · Slim Voxtral {mm['V']:.0f} ms · "
                     f"Whisper {mm['W']:.0f} ms", INK, "bold")
        F.gap(0.03)
        card_note(F, f"Paired against Rumble runs in the same job: Slim Voxtral {r['V']:.2f}x · Whisper {r['W']:.2f}x "
                     "as long", INK2)
        F.gap(0.12)

        def draw(ax, key=key):
            ax.set_xlim(-0.55, 2.55)
            ax.set_ylim(0, 490)
            w = 0.25
            for j, k in enumerate(ORDER):
                for i, val in enumerate(DATA["lat"][key][k]):
                    x = i + (j - 1) * (w + 0.03)
                    round_bar(ax, x - w / 2, 0, w, val, C[k], horizontal=False)
                    ax.text(x, val + 14, f"{val:.0f}", ha="center", fontsize=FS["value"] - 1.0, color=INK,
                            bbox=dict(fc=CARD, ec="none", pad=0.6))
            ax.set_xticks(range(3))
            ax.set_xticklabels(buckets, fontsize=FS["tick"], color=INK)
            ax.set_yticks([0, 200, 400])
            tidy(ax, "y")
        F.text("ms per clip", FS["tick"], MUTED, x=0.075, width=0.5)
        F.gap(0.04)
        chart(F, 1.85, draw, left=0.135, width=0.80, below=0.32)
        F.card_end()
        F.gap(0.14)
    F.text("Slim Voxtral 4-bit (NVFP4) build: 105 ms per clip on the same GPU (1.29x Rumble, paired).", FS["note"], INK2)
    F.gap(0.04)
    footer(F, ["Each model ran interleaved with Rumble (A-B-B-A) on the same GPU."])
    F.render("2_single_request.png")


def img_load():
    F = Flow()
    header(F, "Throughput under load",
           "Seconds of audio transcribed per wall-clock second (audio sec / sec) by one vLLM server on one NVIDIA GPU, "
           "as the number of users at once grows. Higher is better.",
           "Load:", LOAD_TAKEAWAY, fair=FAIR_T)
    N = DATA["N"]
    MK = {"R": "o", "V": "o", "W": "D"}

    def lines(ax, key, keys, ymax, ticks, gap):
        ends = []
        for k in keys:
            v = DATA["thr"][key][k]
            ls = (0, (4, 2)) if k == "W" else "-"
            ax.plot(N, v, color=C[k], lw=2.4, ls=ls, solid_capstyle="round", dash_capstyle="round", zorder=3)
            ax.plot(N, v, MK[k], ms=6.5 if k != "W" else 5.5, color=C[k], mec=CARD, mew=0.8, zorder=4)
            ends.append(v[-1])
        for k, ypos in zip(keys, spread(ends, gap)):
            v = DATA["thr"][key][k][-1]
            ax.annotate(f"{int(v + 0.5):,}  {SHORT[k]}", xy=(256, v), xytext=(380, ypos), textcoords="data",
                        va="center", fontsize=FS["note"], color=INK, annotation_clip=False,
                        bbox=dict(fc=CARD, ec="none", pad=0.8),
                        arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.8, shrinkA=1, shrinkB=4))
        ax.set_xscale("log", base=4)
        ax.set_xticks(N)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
        ax.minorticks_off()
        ax.set_xlim(0.75, 300)
        ax.set_ylim(0, ymax)
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
        tidy(ax, "y")

    for key, gname, gsub in GPUS:
        p = DATA["p50_256"][key]
        F.card_begin()
        card_head(F, gname, gpu_sub(gsub, key))
        chart(F, 2.0, lambda ax, key=key: lines(ax, key, ORDER, 1750, [0, 500, 1000, 1500], 260),
              left=0.15, width=0.53, below=0.30)
        F.text("Zoom: Slim Voxtral vs Whisper (Whisper dashed, diamonds)", FS["cardsub"], MUTED, "bold", x=0.075,
               width=0.86)
        F.gap(0.08)
        zmax = 400 if key == "gpu" else 260
        zt = [0, 100, 200, 300] if key == "gpu" else [0, 100, 200]
        chart(F, 1.25, lambda ax, key=key, zmax=zmax, zt=zt: lines(ax, key, ["V", "W"], zmax, zt, zmax * 0.12),
              left=0.15, width=0.53, below=0.30)
        F.text("users sending audio at the same time (both charts)", FS["tick"], MUTED, x=0.15, width=0.6)
        F.gap(0.10)
        q = DATA["p95_256"][key]
        card_note(F, f"Request latency with 256 users at once (median / slowest 5 %): Rumble {p['R']} / {q['R']} s · "
                     f"Slim Voxtral {p['V']} / {q['V']} s · Whisper {p['W']} / {q['W']} s", INK, "bold")
        F.card_end()
        F.gap(0.14)
    footer(F, ["Closed-loop load with real clips over the OpenAI-compatible streaming API; same workload and server "
               "settings for all three (batch budget 8,192 tokens, same audio decoding). Two runs per model in one job. "
               "Latency includes queueing and the streamed response."])
    F.render("3_many_requests.png")


def img_long():
    F = Flow()
    header(F, "Transcribing 3.87 hours of audiobooks",
           "Wall-clock seconds for all 4 recordings on one NVIDIA GPU: splitting at pauses plus transcription, up to "
           "64 pieces at once on one vLLM server. Lower is better.",
           "Long audio:", LONG_TAKEAWAY, fair=FAIR_T)
    for key, gname, gsub in GPUS:
        F.card_begin()
        card_head(F, gname, gpu_sub(gsub, key))
        draw = hbars(DATA["long"][key], 60, [0, 20, 40, 60], lambda v: f"{v} s")
        chart(F, 1.20, draw, left=0.25, width=0.66, below=0.30)
        F.card_end()
        F.gap(0.14)
    F.card_begin(tint="#f9fafb")
    card_head(F, "The audiobooks", "4 public readings of classic Bengali books, 3.87 h in total; the reference text "
              "is the book itself")
    books = [("Atithi", "Rabindranath Tagore", "65.0 min", "Wikimedia Commons (CC BY-SA 4.0)"),
             ("Monihara", "Rabindranath Tagore", "58.6 min", "Wikimedia Commons (CC BY-SA 4.0)"),
             ("Pather Panchali, part 1", "Bibhutibhushan Bandyopadhyay", "65.1 min",
              "YouTube, Bengali Classics by Arnab"),
             ("Chander Pahar, part 1 of 5", "Bibhutibhushan Bandyopadhyay", "43.2 min",
              "YouTube, Golpokothon by Kollol")]
    for title, author, mins, src in books:
        card_note(F, f"• {title} ({author}) · {mins} · {src}")
        F.gap(0.05)
    card_note(F, "The recordings are not redistributed.", MUTED)
    F.card_end()
    footer(F, ["Identical pieces (at most 25 s) for every model, one vLLM server per model with the same settings "
               "(batch budget 8,192 tokens, same audio decoding); mean of two runs. Accuracy on this audio is on the "
               "accuracy card."])
    F.render("4_long_audio.png")


def num(s):
    m = re.search(r"[0-9][0-9,.]*", s)
    return float(m.group(0).replace(",", "")) if m else 0.0


def img_summary():
    F = Flow()
    pv = " ‡" if PROVISIONAL else ""
    header(F, "Three Bengali speech-to-text models",
           "One-page summary, all measured on one GPU. In rows with a winner, the best value is bold and "
           "ticked.", "", "", legend=False)
    groups = [
        ("Size", [("Parameters", {"R": "423 M", "V": "1.8 B", "W": "764 M"}, None),
                  ("Weights in GPU memory", {"R": "0.81 GiB", "V": "3.43 GiB", "W": "1.42 GiB"}, "min"),
                  ("Download size", {"R": "0.85 GB", "V": "3.66 GB", "W": "3.06 GB *"}, "min")]),
        ("Word error rate, % (lower is better)", [
            ("SVQ test", {k: f"{v:.2f}" for k, v in DATA["acc"][0][2].items()}, "min"),
            ("Code-mixed", {k: f"{v:.2f}" for k, v in DATA["acc"][1][2].items()}, "min"),
            ("Long audio (rough guide)", {k: f"≈ {v:.1f}" for k, v in DATA["acc"][2][2].items()}, None)]),
        ("No-speech test", [
            ("Clips with invented words", {k: f"{100 * v / 1099:.0f} %" for k, v in DATA["nospeech"].items()}, "min")]),
        ("Speed", [
            ("Latency, 1 clip (average)", {k: f"{v:.0f} ms" for k, v in DATA["lat_mean"]["gpu"].items()}, "min"),
            ("Max throughput (audio sec/sec)" + pv, {k: f"{max(v):,.0f}" for k, v in DATA["thr"]["gpu"].items()}, "max"),
            ("Time for 3.87 h of audiobooks" + pv, {k: f"{v} s" for k, v in DATA["long"]["gpu"].items()}, "min")]),
        ("Licence", [("Use", {"R": "Research †", "V": "Research †", "W": "Apache 2.0"}, None)]),
    ]
    cols = [0.075, 0.45, 0.615, 0.775]
    F.card_begin()

    def hdr(fig, y, H):
        for j, k in enumerate(ORDER):
            fig.add_artist(Line2D([cols[j + 1] + 0.007], [1 - (y + 0.15) / H], marker="o", ms=8, color=C[k], mew=0,
                                  transform=fig.transFigure))
            fig.text(cols[j + 1] + 0.026, 1 - (y + 0.15) / H, {"R": "Rumble", "V": "Slim\nVoxtral",
                                                                "W": "Tugstugi\nWhisper"}[k],
                     fontsize=FS["head"] - 1.6, weight="bold", color=INK, va="center", linespacing=1.0)
    F.add(0.40, hdr)
    for gname, rows in groups:
        F.gap(0.08)
        F.text(gname.upper(), FS["kicker"], KICK, "bold", x=0.075, width=0.86)
        F.gap(0.05)
        for i, (label, vals, rule) in enumerate(rows):
            best = (min if rule == "min" else max)(num(vals[k]) for k in ORDER) if rule else None
            lines = wrap(label, FS["note"], 0.34)
            rh = max(0.40, 0.18 + len(lines) * lh(FS["note"]))

            def row(fig, y, H, vals=vals, best=best, i=i, lines=lines, rh=rh):
                if i % 2 == 0:
                    fig.add_artist(FancyBboxPatch((0.055, 1 - (y + rh) / H), 0.89, rh / H, transform=fig.transFigure,
                                                  boxstyle="round,pad=0,rounding_size=0.012", fc="#f6f7f9", ec="none",
                                                  mutation_aspect=W_IN / H, zorder=-1))
                for li, ln in enumerate(lines):
                    fig.text(cols[0], 1 - (y + rh / 2 + (li - (len(lines) - 1) / 2) * lh(FS["note"])) / H, ln,
                             fontsize=FS["note"], color=INK2, va="center")
                for j, k in enumerate(ORDER):
                    isb = best is not None and num(vals[k]) == best
                    fig.text(cols[j + 1], 1 - (y + rh / 2) / H, vals[k] + (" ✓" if isb else ""),
                             fontsize=FS["note"], color=INK, va="center", weight="bold" if isb else "normal")
            F.add(rh, row)
    F.card_end()
    notes = ["* Whisper's released file is 32-bit (3.06 GB); vLLM loads it as 16-bit (1.42 GiB). "
             "† research-only, non-commercial."]
    if PROVISIONAL:
        notes.append("‡ Provisional: the server numbers are being re-measured with a larger vLLM batch budget.")
    footer(F, notes)
    F.render("5_summary.png")


def img_best():
    F = Flow()
    header(F, "Each model at its best",
           "The fastest setup we could find for each model on one NVIDIA GPU, with the same CPU and RAM "
           "for all. Every setup was measured, not assumed.",
           "Best case:", "Rumble reaches 1,922 audio sec/sec, about 6x Slim Voxtral (331) and Whisper (312). One clip: Rumble "
           "66 ms, Slim Voxtral 146 ms (its 4-bit build 92 ms), Whisper 242 ms.", fair="Same GPU, CPU and RAM · same audio · greedy decoding · vLLM 0.34")
    N = BEST["N"]
    F.card_begin()
    card_head(F, "Throughput under load", "audio sec / sec as users at once grow · higher is better")

    def draw(ax):
        ends = []
        for k, name, sub, thr, p50, lf, failed in BEST["arms"]:
            ls = (0, (1.5, 1.5)) if failed else ((0, (4, 2)) if k == "W" else ((0, (2, 1.4)) if k == "V4" else "-"))
            col = "#f4a582" if failed else C[k]
            ax.plot(N, thr, color=col, lw=2.4, ls=ls, solid_capstyle="round", dash_capstyle="round", zorder=3)
            ax.plot(N, thr, {"W": "D", "V4": "s"}.get(k, "o"), ms=5.5, color=col, mec=CARD, mew=0.8, zorder=4)
            ends.append(thr[-1])
        for (k, name, sub, thr, p50, lf, failed), ypos in zip(BEST["arms"], spread(ends, 230)):
            short = {"ehzawad/Rumble-2-Flash-bn": "Rumble", "ehzawad/Voxtral-Mini-Slim-bn": "Slim Voxtral", "ehzawad/Voxtral-Mini-Slim-bn-NVFP4": "Slim 4-bit",
                     "bengaliAI/tugstugi_bengaliai-asr_whisper-medium": "Whisper"}.get(name, name)
            ax.annotate(f"{int(thr[-1] + 0.5):,}  {short}{' *' if failed else ''}", xy=(256, thr[-1]), xytext=(380, ypos),
                        textcoords="data", va="center", fontsize=FS["note"] - 0.6, color=INK, annotation_clip=False,
                        bbox=dict(fc=CARD, ec="none", pad=0.8),
                        arrowprops=dict(arrowstyle="-", color="#9ca3af", lw=0.8, shrinkA=1, shrinkB=4))
        ax.set_xscale("log", base=4)
        ax.set_xticks(N)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}"))
        ax.minorticks_off()
        ax.set_xlim(0.75, 300)
        ax.set_ylim(0, 2100)
        ax.set_yticks([0, 500, 1000, 1500, 2000])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x):,}"))
        tidy(ax, "y")
    chart(F, 2.3, draw, left=0.15, width=0.46, below=0.30)
    F.text("users sending audio at the same time", FS["tick"], MUTED, x=0.15, width=0.6)
    F.card_end()
    F.gap(0.14)
    # per-model table: setup, single clip, audiobooks
    F.card_begin()
    card_head(F, "Each model's best setup")
    for k, name, sub, thr, p50, lf, failed in BEST["arms"]:
        def row(fig, y, H, k=k, name=name, sub=sub, thr=thr, p50=p50, lf=lf):
            fig.add_artist(Line2D([0.082], [1 - (y + 0.15) / H], marker="o", ms=8, color=C[k], mew=0,
                                  transform=fig.transFigure))
            fig.text(0.105, 1 - (y + 0.15) / H, name, fontsize=FS["note"] - 0.6, color=INK, weight="bold", va="center")
            fig.text(0.105, 1 - (y + 0.38) / H, sub, fontsize=FS["cardsub"] - 0.6, color=MUTED, va="center")
            fig.text(0.105, 1 - (y + 0.62) / H, f"{int(thr[-1] + 0.5):,} audio s/s at 256  ·  1 clip {p50} ms  ·  "
                     f"3.87 h in {lf} s", fontsize=FS["note"] - 0.8, color=INK, va="center")
        F.add(0.80, row)
    F.card_end()
    F.gap(0.14)
    F.card_begin(tint="#f9fafb")
    card_head(F, "How these were chosen")
    for t in ["• Each lever was screened on the same GPU and kept only if it helped by 5 % or more without slowing "
              "single requests by more than 5 %.",
              "• Rumble was CPU-bound: 4 API servers took it from about 1,750 to 1,922. An 8-bit memory cache added 15 % "
              "more under load but slowed single requests by 21 %, so it is not used.",
              "• Whisper: nothing beyond the batch budget helped (more API servers, more GPU memory, larger stream "
              "chunks: all within 1 %).",
              ENGINE_NOTE,
              "• Slim Voxtral: the GPU was fully busy, so more API servers or larger stream chunks did not help (within 1 %).",
              "• Slim Voxtral 4-bit (NVFP4) build: same accuracy (SVQ 16.37 vs 16.44 WER for 16-bit) and faster on a "
              "single clip (92 vs 146 ms); slightly slower under full load (317 vs 331).",
              ]:
        card_note(F, t)
        F.gap(0.06)
    F.card_end()
    footer(F, ["All on vLLM 0.34 with the same audio decoding and batch budget (8,192 tokens); like-for-like numbers "
               "are on the previous images."])
    F.render("6_each_at_its_best.png")


def img_overview():
    """One-page summary at iPhone Pro screenshot size: 1206 x 2622 px (6.03 x 13.11 in at 200 dpi)."""
    global W_IN
    old = W_IN
    W_IN = 6.03
    try:
        F = Flow()
        F.text(KICKER, FS["kicker"] - 0.6, KICK, "bold")
        F.gap(0.05)
        F.text("Bengali speech-to-text: 3 models", FS["title"] - 1.5, INK, "bold")
        F.gap(0.06)
        lf = FS["legend"] - 0.8

        def pills(fig, y, H):
            x = 0.05
            for k in ORDER:
                w = 0.05 + 0.0118 * len(NAME[k]) * lf / 9.0
                fig.add_artist(FancyBboxPatch((x, 1 - (y + 0.25) / H), w, 0.25 / H, transform=fig.transFigure,
                                              boxstyle="round,pad=0,rounding_size=0.02", fc=CARD, ec=GRID, lw=0.8,
                                              mutation_aspect=W_IN / H))
                fig.add_artist(Line2D([x + 0.019], [1 - (y + 0.125) / H], marker="o", ms=7, color=C[k], mew=0,
                                      transform=fig.transFigure))
                fig.text(x + 0.034, 1 - (y + 0.125) / H, NAME[k], fontsize=lf, color=INK, va="center")
                x += w + 0.01
        F.add(0.25, pills)
        F.gap(0.08)
        F.text("✓  One NVIDIA GPU · vLLM 0.34 · same audio, scoring and settings", FS["fair"] - 0.6, "#0f766e", "bold")
        F.gap(0.03)
        F.text("Hardware: " + HW, FS["fair"] - 1.6, INK2)
        F.gap(0.12)

        def bars(groups, xmax, hib_list, fmts):
            def draw(ax):
                n = len(groups)
                ax.set_xlim(0, 1)
                ax.set_ylim(-0.6, n * 3.4 - 0.9)
                for i, ((lab, vals), hib, fmt) in enumerate(zip(groups, hib_list, fmts)):
                    base = (n - 1 - i) * 3.4
                    best = None if hib is None else (max if hib else min)(vals.values())
                    for j, k in enumerate(ORDER):
                        y = base + (2 - j) * 0.9
                        w = vals[k] / xmax[i]
                        round_bar(ax, 0, y - 0.33, w, 0.66, C[k], r_px=4)
                        ax.text(w + 0.014, y, fmt(vals[k]), va="center", fontsize=FS["value"] - 1.2, color=INK,
                                weight="bold" if vals[k] == best else "normal", bbox=dict(fc=CARD, ec="none", pad=0.5))
                    ax.text(-0.03, base + 0.9, lab, ha="right", va="center", fontsize=FS["note"] - 0.6, color=INK,
                            linespacing=1.15)
                ax.set_yticks([])
                ax.set_xticks([])
                ax.grid(False)
                ax.spines["bottom"].set_visible(False)
            return draw

        # accuracy
        F.card_begin(pad=0.12)
        card_head(F, "Word errors, %  ·  shorter bar = better")
        groups = [("SVQ\n5,300 clips", DATA["acc"][0][2]), ("Code-mixed\n1,301 clips", DATA["acc"][1][2]),
                  ("Audiobooks\n3.87 h *", DATA["acc"][2][2])]
        chart(F, 2.15, bars(groups, [37, 37, 37], [False, False, None], [lambda v: f"{v:.2f}"] * 3),
              left=0.30, width=0.56, below=0.06)
        F.gap(0.04)
        card_note(F, "Silence test, clips with invented words: Rumble 0 % · Slim Voxtral 0 % · Whisper 100 %", INK, "bold")
        F.gap(0.03)
        card_note(F, "* rough guide: book text as reference.", MUTED)
        F.card_end(pad=0.12)
        F.gap(0.12)
        # speed, like-for-like
        F.card_begin(pad=0.12)
        card_head(F, "Speed vs Whisper  ·  Whisper = 1x, longer = faster")
        lat = DATA["lat_mean"]["gpu"]
        thr = {k: v[-1] for k, v in DATA["thr"]["gpu"].items()}
        lng = DATA["long"]["gpu"]
        rel = [("One clip at a time", {k: lat["W"] / lat[k] for k in ORDER},
                {k: f"{lat[k]:.0f} ms" for k in ORDER}),
               ("256 clips at once", {k: thr[k] / thr["W"] for k in ORDER},
                {k: f"{thr[k]:,.0f}" for k in ORDER}),
               ("3.87 h of audiobooks", {k: lng["W"] / lng[k] for k in ORDER},
                {k: f"{lng[k]} s" for k in ORDER})]

        def xfmt(v):
            return "1x" if abs(v - 1) < 1e-9 else (f"{v:.2f}x" if v < 1.2 else f"{v:.1f}x")

        def spd(ax):
            n = len(rel)
            xmax = 5.6
            ax.set_xlim(0, xmax)
            ax.set_ylim(-0.6, n * 3.4 - 0.9)
            ax.axvline(1.0, color="#9ca3af", lw=0.9, ls=(0, (3, 2)), zorder=1)
            for i, (lab, vals, raw) in enumerate(rel):
                base = (n - 1 - i) * 3.4
                for j, k in enumerate(ORDER):
                    y = base + (2 - j) * 0.9
                    round_bar(ax, 0, y - 0.33, vals[k], 0.66, C[k], r_px=4)
                    ax.text(vals[k] + 0.08, y, xfmt(vals[k]), va="center", fontsize=FS["value"] - 1.0, color=INK,
                            weight="bold" if k == "R" else "normal", bbox=dict(fc=CARD, ec="none", pad=0.5))
                ax.text(-0.12, base + 1.25, lab, ha="right", va="center", fontsize=FS["note"] - 0.6, color=INK)
                ax.text(-0.12, base + 0.45, " · ".join(raw[k] for k in ORDER) + ("" if i != 1 else " audio s/s"),
                        ha="right", va="center",
                        fontsize=FS["cardsub"] - 2.0, color=MUTED)
            ax.text(1.0, n * 3.4 - 1.0, "Whisper", ha="center", va="bottom", fontsize=FS["cardsub"] - 1.6, color=MUTED)
            ax.set_yticks([])
            ax.set_xticks([])
            ax.grid(False)
            ax.spines["bottom"].set_visible(False)
        chart(F, 2.25, spd, left=0.33, width=0.62, below=0.06)
        F.gap(0.04)
        card_note(F, "Example: with 256 users at once Rumble does 4.7x the work of Whisper in the same time. Server runs: "
                     "the same CPU and RAM for every model.", MUTED)
        F.card_end(pad=0.12)
        F.gap(0.12)
        # best case: plain measured values, one column per model
        F.card_begin(pad=0.12)
        card_head(F, "Each at its best", "same GPU, CPU and RAM for all · best value bold")
        arms = {a[0]: a for a in BEST["arms"] if not a[6]}
        vcols = {"R": 0.49, "V": 0.625, "V4": 0.765, "W": 0.895}
        hname = {"R": "Rumble", "V": "Slim", "V4": "Slim 4-bit", "W": "Whisper"}

        def hdr(fig, y, H):
            for k, x in vcols.items():
                fig.add_artist(Line2D([x], [1 - (y + 0.08) / H], marker="o", ms=7, color=C[k], mew=0,
                                      transform=fig.transFigure))
                fig.text(x, 1 - (y + 0.24) / H, hname[k], fontsize=FS["cardsub"] - 1.6, color=INK, va="center",
                         ha="center", weight="bold")
        F.add(0.34, hdr)
        rows = [("256 clips at once", "audio s/s · higher = better", {k: arms[k][3][-1] for k in vcols}, max,
                 lambda v: f"{v:,.0f}"),
                ("One clip", "ms · lower = better", {k: arms[k][4] for k in vcols}, min, lambda v: f"{v:.0f}"),
                ("3.87 h of audiobooks", "seconds · lower = better", {k: arms[k][5] for k in vcols}, min,
                 lambda v: f"{v:.1f}")]
        for lab, unit, vals, rule, fmt in rows:
            best = rule(vals.values())

            def row(fig, y, H, lab=lab, unit=unit, vals=vals, best=best, fmt=fmt):
                fig.add_artist(Line2D([0.075, 0.955], [1 - y / H, 1 - y / H], color="#e5e7eb", lw=0.8,
                                      transform=fig.transFigure))
                fig.text(0.075, 1 - (y + 0.17) / H, lab, fontsize=FS["note"] - 0.6, color=INK, va="center")
                fig.text(0.075, 1 - (y + 0.34) / H, unit, fontsize=FS["cardsub"] - 1.8, color=MUTED, va="center")
                for k, x in vcols.items():
                    fig.text(x, 1 - (y + 0.24) / H, fmt(vals[k]), fontsize=FS["note"] + 0.6, color=INK, va="center",
                             ha="center", weight="bold" if vals[k] == best else "normal")
            F.add(0.46, row)
        card_note(F, "Rumble 16-bit, 4 API servers · Slim 16-bit and 4-bit (NVFP4), same accuracy · Whisper batch "
                     "budget 8,192 · all on vLLM.", MUTED)
        F.card_end(pad=0.12)
        F.gap(0.10)
        F.text("Code, test data and raw results: github.com/ehzawad/bengali-stt-vllm-benchmark", FS["note"] - 1.2, MUTED)
        F.render("0_overview_iphone.png", top=0.70, bottom=0.30, height=13.11)  # clear the Dynamic Island / home bar
    finally:
        W_IN = old

if __name__ == "__main__":
    style()
    img_accuracy(); img_nospeech(); img_latency(); img_load(); img_long(); img_summary(); img_best(); img_overview()
