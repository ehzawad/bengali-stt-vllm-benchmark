"""Hypothesis views and loop statistics used by every scorer in this repository.

View A: the transcript as decoded.
View D (all published accuracy numbers): every 25-s piece's text separately -> collapse(): whitespace words, scan left to
right, at position i try n = 1..4 (smallest first); if words[i:i+n] occurs k >= 4 times in a row keep ONE copy and
continue after the run, else keep words[i]. Pieces are then joined with single spaces. The same rule is applied to every
model; on the clean test sets it changes almost nothing (no model produced loops there).
"""


def collapse(w):
    out, i = [], 0
    while i < len(w):
        done = False
        for n in range(1, 5):
            if i + n > len(w):
                break
            g, k = w[i:i + n], 1
            while w[i + k * n:i + (k + 1) * n] == g:
                k += 1
            if k >= 4:
                out += g; i += k * n; done = True
                break
        if not done:
            out.append(w[i]); i += 1
    return out


def join(pieces, f=collapse):
    """pieces: list of piece texts (str) or dicts with a "text" key."""
    t = [" ".join(f((p["text"] if isinstance(p, dict) else p).split())).strip() for p in pieces]
    return " ".join(x for x in t if x)


def has_loop(words):
    """>= 5 consecutive copies of a 1-4 word n-gram."""
    for n in range(1, 5):
        for i in range(0, len(words) - 5 * n + 1):
            g = words[i:i + n]
            if all(words[i + k * n:i + (k + 1) * n] == g for k in range(1, 5)):
                return True
    return False


def loop_runs(w, k_min):
    """number of runs of >= k_min consecutive copies of a 1-4 word n-gram, and the words they would remove."""
    i, runs, removed = 0, 0, 0
    while i < len(w):
        hit = False
        for n in range(1, 5):
            g, k = w[i:i + n], 1
            if len(g) < n:
                break
            while w[i + k * n:i + (k + 1) * n] == g:
                k += 1
            if k >= k_min:
                runs += 1; removed += (k - 1) * n; i += k * n; hit = True
                break
        if not hit:
            i += 1
    return runs, removed
