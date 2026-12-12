import re, html, sys, time, urllib.request
def get(u):
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0 (compatible; research-text-fetch)"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "replace")
def paras(s):
    out=[]
    a = max(s.find('<div class="head">'), s.find('<div class="galpohead">')); b = s.find("স্বত্ত্বাধিকার", a)
    body = s[a:b]
    body = body[body.find("</div>") + 6:]
    body = re.split(r"<div id=\"nav|<div class=\"(?:links|terms)", body)[0]
    for p in re.split(r"<p[^>]*>", body):
        t = html.unescape(re.sub(r"<[^>]+>", " ", p)); t = re.sub(r"\s+", " ", t).strip()
        if re.search(r"[ঀ-৿]", t): out.append(t)
    return out
node, name = sys.argv[1], sys.argv[2]
u = f"https://rabindra-rachanabali.nltr.org/node/{node}"; allp=[]; pages=[]
while True:
    s = get(u); pg = re.search(r'name="page"\s+value="([^"]+)"', s).group(1); tot = re.search(r'/([০-৯]+)</span>', s).group(1)
    ps = paras(s); allp += ps; pages.append((u, pg, len(ps)))
    print(u, pg, tot, len(ps), file=sys.stderr)
    if pg == tot: break
    m = re.search(r'<a class="tooltip" href="(/node/\d+)"><img src="/themes/rabindra/images/rightarrow_big.gif"', s)
    u = "https://rabindra-rachanabali.nltr.org" + m.group(1); time.sleep(1)
open(f"{name}.txt","w",encoding="utf-8").write("\n".join(allp)+"\n")
print(name, len(allp), sum(len(p.split()) for p in allp), file=sys.stderr)
