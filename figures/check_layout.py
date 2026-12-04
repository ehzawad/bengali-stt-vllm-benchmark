"""Fail if any two text boxes overlap or any text runs past the right margin, in every image."""
import importlib.util, itertools, sys
import matplotlib.pyplot as plt
from matplotlib.text import Text
spec = importlib.util.spec_from_file_location("mi", "make_images.py"); mi = importlib.util.module_from_spec(spec); spec.loader.exec_module(mi)
issues = []
def render(self, name, top=0.28, bottom=0.26, height=None):
    H = top + bottom + sum(h for h, _ in self.ops if not isinstance(h, str))
    if height: H = max(H, height)
    fig = plt.figure(figsize=(mi.W_IN, H), dpi=mi.DPI); y = top
    for h, fn in self.ops:
        if isinstance(h, str): continue
        if fn: fn(fig, y, H)
        y += h
    fig.canvas.draw(); r = fig.canvas.get_renderer(); boxes = []
    for t in fig.texts:
        if t.get_text().strip(): boxes.append((t.get_text()[:45], t.get_window_extent(r)))
    for ax in fig.axes:
        for t in ax.get_xticklabels() + ax.get_yticklabels() + ax.texts + [ax.xaxis.label, ax.yaxis.label]:
            if t.get_text().strip() and t.get_visible(): boxes.append((t.get_text()[:45], Text.get_window_extent(t, r)))  # text only, not annotation arrows
    W = fig.bbox.width
    for (a, ba), (b, bb) in itertools.combinations(boxes, 2):
        ov = min(ba.x1, bb.x1) - max(ba.x0, bb.x0); oh = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
        if ov > 1 and oh > 1: issues.append((name, "OVERLAP", a, b))
    for a, ba in boxes:
        if ba.x1 > W * 0.945 or ba.x0 < W * 0.045: issues.append((name, "EDGE", a, f"x1={ba.x1/W:.3f}"))
    plt.close(fig)
mi.Flow.render = render
mi.style(); mi.img_accuracy(); mi.img_nospeech(); mi.img_latency(); mi.img_concurrency(); mi.img_long(); mi.img_summary(); mi.img_best(); mi.img_overview()
for i in issues: print(*i)
print("issues:", len(issues)); sys.exit(1 if issues else 0)
