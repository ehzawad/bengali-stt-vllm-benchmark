"""Wikisource djvu page range -> plain text (body only: <noinclude> header/footer removed, templates/markup stripped)."""
import json, re, sys, time, urllib.request, urllib.parse
UA = {"User-Agent": "research-text-fetch/1.0 (non-commercial ASR evaluation)"}
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
def api(**q):
    q.update(format="json", formatversion=2)
    u = "https://bn.wikisource.org/w/api.php?" + urllib.parse.urlencode(q)
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60))
def clean(w):
    w = re.sub(r"<noinclude>.*?</noinclude>", " ", w, flags=re.S)
    w = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", " ", w, flags=re.S)
    for _ in range(5):  # nested templates: keep the visible argument of simple formatting templates
        w = re.sub(r"\{\{(?:c|center|larger|x-larger|xx-larger|smaller|sc|gap|nop|rh|right|bold)\|([^{}|]*)(?:\|[^{}]*)?\}\}", r" \1 ", w, flags=re.I)
        w = re.sub(r"\{\{[^{}]*\}\}", " ", w)
    w = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", w)
    w = re.sub(r"<[^>]+>", " ", w); w = re.sub(r"'{2,}", "", w)
    return re.sub(r"[ \t]+", " ", w).strip()
index, a, b, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
titles = [f"পাতা:{index}/{str(n).translate(BN)}" for n in range(a, b + 1)]
texts = {}
for i in range(0, len(titles), 40):
    j = api(action="query", prop="revisions", rvprop="content", rvslots="main", titles="|".join(titles[i:i + 40]))
    for p in j["query"]["pages"]:
        if "revisions" in p:
            texts[p["title"]] = clean(p["revisions"][0]["slots"]["main"]["content"])
    time.sleep(1)
with open(out, "w", encoding="utf-8") as f:
    for t in titles:
        if t in texts:
            f.write(f"### {t}\n{texts[t]}\n")
print(out, len(texts), "pages", sum(len(v.split()) for v in texts.values()), "words", file=sys.stderr)
