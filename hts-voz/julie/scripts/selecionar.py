#!/usr/bin/env python3
"""Select Julie clips v2 (anti-cut strict, Jardel heard cut starts in v1):
CER<=0.08, hyp word count == ref, first TWO words exact (article a/o
confusion rescued), peak<0.99, 1.8<=dur<=8, F0 175-290, greedy coverage."""
import csv, collections, glob, json, math, os, re, unicodedata
ROOT = "/home/hatch/workspace/hts-voz"; BASE = os.path.join(ROOT, "julie")
_by_id = {}
for _p in glob.glob(os.path.join(BASE, "medicoes*.jsonl")):
    for _l in open(_p, encoding="utf-8"):
        _r = json.loads(_l); _by_id[_r["id"]] = _r
rows = list(_by_id.values())
raw_h = sum(r["duracao_s"] for r in rows) / 3600
all_rows = list(csv.DictReader(open(os.path.join(ROOT, "selecionadas", "metadata.csv"), encoding="utf-8"), delimiter="|"))
lines = open(os.path.join(ROOT, "canora", "scripts", "transcricoes.txt"), encoding="utf-8").read().splitlines()
trans = {r["id"]: line.split() for r, line in zip(sorted(all_rows, key=lambda r: r["id"]), lines)}

def _norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s)).strip()
_ART = {"a","o","as","os","um","uma","uns","umas"}
def first_ok2(r):
    ref = _norm(r["texto"]).split(); hyp = _norm(r.get("hyp","")).split()
    if not ref or len(hyp) != len(ref): return False
    if not (ref[0] == hyp[0] or (ref[0] in _ART and hyp[0] in _ART)): return False
    if len(ref) > 1 and ref[1] != hyp[1]: return False
    return True
cand, rej = [], collections.Counter()
for r in rows:
    if r["cer"] > 0.08: rej["cer"] += 1; continue
    if not first_ok2(r): rej["primeira_palavra"] += 1; continue
    if r["pico"] >= 0.99: rej["pico"] += 1; continue
    if not (2.5 <= r["duracao_s"] <= 8):  # 1.8 killed segment HERest alpha-prune rej["duracao"] += 1; continue
    if not (175 <= r["f0_hz"] <= 290): rej["f0"] += 1; continue
    if r["id"] not in trans: rej["sem_transcricao"] += 1; continue
    r = dict(r, phonemes=trans[r["id"]]); cand.append(r)
print(f"raw {len(rows)} clips {raw_h:.2f}h | filtered {len(cand)} "
      f"{sum(r['duracao_s'] for r in cand)/3600:.2f}h | rejected {dict(rej)}")
def units(r):
    ph = r["phonemes"]; u = set()
    for n in (2, 3):
        for i in range(len(ph) - n + 1): u.add(tuple(ph[i:i+n]))
    return u
for r in cand: r["units"] = units(r)
df = collections.Counter()
for r in cand:
    for u in r["units"]: df[u] += 1
weight = {u: 1.0 / math.sqrt(c) for u, c in df.items()}
for r in cand:
    r["gain"] = sum(weight[u] for u in r["units"])
    r["qbonus"] = 2.0 * (0.10 - r["cer"]) / 0.10
index = collections.defaultdict(list)
for r in cand:
    for u in r["units"]: index[u].append(r)
alive = set(id(r) for r in cand); selected = []; covered = set(); total = 0.0
while total < 2.0 * 3600 and alive:
    best = max((r for r in cand if id(r) in alive),
               key=lambda r: (r["gain"] + r["qbonus"]) / r["duracao_s"])
    alive.discard(id(best)); selected.append(best); total += best["duracao_s"]
    for u in best["units"] - covered:
        for r in index[u]:
            if id(r) in alive: r["gain"] -= weight[u]
    covered |= best["units"]
selected.sort(key=lambda r: r["id"])
with open(os.path.join(BASE, "selecao.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, delimiter="|"); w.writerow(["id", "duration", "f0_hz", "cer", "path", "text"])
    for r in selected:
        w.writerow([r["id"], r["duracao_s"], r["f0_hz"], r["cer"], r["path"], r["texto"]])
all_units = set()
for r in cand: all_units |= r["units"]
f0s = sorted(r["f0_hz"] for r in selected)
stats = {"voice": "julie", "raw_clips": len(rows), "raw_hours": round(raw_h, 3),
         "filtered_clips": len(cand),
         "filtered_hours": round(sum(r["duracao_s"] for r in cand) / 3600, 3),
         "rejected": dict(rej),
         "selected_clips": len(selected), "selected_hours": round(total / 3600, 3),
         "coverage_pct": round(100 * len(covered) / len(all_units), 2),
         "median_f0": f0s[len(f0s)//2],
         "mean_cer": round(sum(r["cer"] for r in selected) / len(selected), 4)}
json.dump(stats, open(os.path.join(BASE, "selecao-stats.json"), "w"), indent=2)
print(json.dumps(stats, indent=2))
