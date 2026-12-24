#!/usr/bin/env python3
"""v2: keep only aligned clips whose mono label starts with a real pause
(>=0.12s) and a first phoneme >=0.04s; drop alignment starting in speech
(cut-start teacher). Report effective hours."""
import collections, csv, json, os, sys
from xml.etree.ElementTree import Element, SubElement, tostring
voice=sys.argv[1]; BASE="/home/hatch/workspace/hts-voz/jardel"
rows=list(csv.DictReader(open(os.path.join(BASE,"selecao.csv"),encoding="utf-8"),delimiter="|"))
mapping=json.load(open(os.path.join(BASE,"treino","file_name_mapping.json")))
mono_dir=os.path.join(BASE,"treino","data","labels","mono")
kept=[]; rej=collections.Counter()
for name in sorted(mapping):
    lab=os.path.join(mono_dir,name+".lab")
    if not os.path.exists(lab): rej["sem_alinhamento"]+=1; continue
    def drop(reason):
        rej[reason]+=1; os.remove(lab)
    segs=[]
    for line in open(lab):
        p=line.split()
        if len(p)>=3: segs.append((int(p[0]),int(p[1]),p[2]))
    if not segs or segs[0][2]!="pau": drop("sem_pau_inicial"); continue
    pau=(segs[0][1]-segs[0][0])/1e7
    if pau<0.12: drop("pau_curto"); continue
    if len(segs)<2: drop("curto"); continue
    first=(segs[1][1]-segs[1][0])/1e7
    if first<0.04: drop("primeiro_fonema_curto"); continue
    durs=[(b-a)/1e7 for a,b,lab in segs[1:-1] if lab!="pau"]
    if durs and sum(1 for d in durs if d<0.03)/len(durs)>0.20:
        drop("muitos_fonemas_curtos"); continue
    kept.append(mapping[name])
by_id={r["id"]:r for r in rows}
root=Element("speak"); root.attrib["xml:lang"]="pt-BR"
for cid in kept:
    s=SubElement(root,"s"); s.attrib["{http://www.w3.org/XML/1998/namespace}id"]=cid; s.text=by_id[cid]["text"]
open(os.path.join(BASE,"text-aligned.ssml"),"wb").write(tostring(root,encoding="UTF-8"))
cfgp=os.path.join(BASE,"treino","training.cfg"); cfg=json.load(open(cfgp))
cfg["text"]=os.path.join(BASE,"text-aligned.ssml"); json.dump(cfg,open(cfgp,"w"),indent=2,sort_keys=True)
hours=sum(float(by_id[c]["duration"]) for c in kept)/3600
print(f"aligned-kept {len(kept)}/{len(rows)} {hours:.3f}h rejected {dict(rej)}")
json.dump({"aligned":len(kept),"total":len(rows),"aligned_hours":round(hours,3),
           "rejected":dict(rej)},
          open(os.path.join(BASE,"alinhamento-stats.json"),"w"),indent=2)
