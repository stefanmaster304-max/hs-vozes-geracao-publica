#!/usr/bin/env python3
import csv, json, os, shutil, sys
from xml.etree.ElementTree import Element, SubElement, tostring
voice=sys.argv[1]; ROOT="/home/hatch/workspace/hts-voz"; BASE=os.path.join(ROOT,"jardel")
PILOT=os.path.join(ROOT,"piloto","treino"); TREINO=os.path.join(BASE,"treino")
rows=list(csv.DictReader(open(os.path.join(BASE,"selecao.csv"),encoding="utf-8"),delimiter="|"))
rows.sort(key=lambda r:r["id"])
root=Element("speak"); root.attrib["xml:lang"]="pt-BR"
for r in rows:
    s=SubElement(root,"s"); s.attrib["{http://www.w3.org/XML/1998/namespace}id"]=r["id"]; s.text=r["text"]
open(os.path.join(BASE,"text.ssml"),"wb").write(tostring(root,encoding="UTF-8"))
shutil.copy(os.path.join(ROOT,"intermediario","test.ssml"),os.path.join(BASE,"test.ssml"))
if not os.path.isdir(TREINO):
    shutil.copytree(PILOT,TREINO,ignore=shutil.ignore_patterns(
        "htk","models","trees","voices","log","*.log","gen","gv","stats","edfiles",
        "proto","configs","mspf","cmp","lists","scp","questions","raw","wav","lf0",
        "mgc","bap","labels","file_name_mapping.json","trim.json"))
for d in ["raw","wav","lf0","mgc","bap","labels/gen"]:
    os.makedirs(os.path.join(TREINO,"data",d),exist_ok=True)
os.makedirs(os.path.join(BASE,"wav-src"),exist_ok=True)
shutil.copy(os.path.join(PILOT,"data","bpf.txt"),os.path.join(TREINO,"data","bpf.txt"))
cfg=json.load(open(os.path.join(PILOT,"training.cfg")))
cfg.update({"text":os.path.join(BASE,"text.ssml"),"test":os.path.join(BASE,"test.ssml"),
 "wavedir":os.path.join(BASE,"wav-src"),"outdir":os.path.join(BASE,"voz-exportada"),
 "use_gv":False,"volume":-24,"speaker":voice,
 "gender":"male",
 "seg_inc_mix_steps":[2],
 "lower_f0":70,
 "upper_f0":250})
json.dump(cfg,open(os.path.join(TREINO,"training.cfg"),"w"),indent=2,sort_keys=True)
mapping={}
for i,r in enumerate(rows,1):
    out=f"RHVoice_{voice}_{i:04d}"; mapping[out]=r["id"]
    dst=os.path.join(BASE,"wav-src",r["id"]+".wav")
    if not os.path.exists(dst):
        # Anti-cut safeguard v2: pad 400 ms digital silence at both ends so the
        # pause label never learns speech (clips start in loud speech).
        import numpy as np
        from scipy.io import wavfile
        if r["path"].endswith(".flac"):
            import soundfile as sf
            x,sr=sf.read(r["path"],dtype="int16")
        else:
            sr,x=wavfile.read(r["path"])
        if x.ndim>1: x=x[:,0]
        pad=np.zeros(int(0.25*sr),dtype=x.dtype)
        wavfile.write(dst,sr,np.concatenate([pad,x,pad]))
mk=os.path.join(TREINO,"data","Makefile")
if os.path.exists(mk):
    t=open(mk).read().replace("luanova",voice).replace("/home/hatch/workspace/hts-voz/piloto/treino",TREINO); open(mk,"w").write(t)
json.dump(mapping,open(os.path.join(TREINO,"file_name_mapping.json"),"w"),indent=0)
print(voice,"prepared",len(rows),"clips")
