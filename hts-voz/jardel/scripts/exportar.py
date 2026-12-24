#!/usr/bin/env python3
"""Export voice, convert, synth test phrases via RHVoice fork ONLY, measure."""
import json, os, shutil, subprocess, sys
import numpy as np
from scipy.io import wavfile
from xml.etree.ElementTree import Element, SubElement, tostring
voice=sys.argv[1]; ROOT="/home/hatch/workspace/hts-voz"; BASE=os.path.join(ROOT,"jardel")
TREINO=os.path.join(BASE,"treino"); PY=os.path.join(ROOT,"venv","bin","python")
VBU=os.path.join(ROOT,"toolchain","RHVoice","src","scripts","general","voice-building-utils")
env=dict(os.environ,RHVOICE_DATA_PATH=os.path.join(ROOT,"toolchain","RHVoice","data"),
         PERL5LIB=os.path.join(TREINO,"scripts"))
subprocess.check_call([PY,VBU,"export-voice"],cwd=TREINO,env=env)
voice_dir=os.path.join(BASE,"voz-exportada",voice); data_dir=os.path.join(voice_dir,"24000")
orig=os.path.join(data_dir,"voice.data.orig-hts22")
if not os.path.exists(orig): shutil.copy(os.path.join(data_dir,"voice.data"),orig)
subprocess.check_call([PY,os.path.join(ROOT,"piloto","converter-voz.py"),orig,
                       os.path.join(data_dir,"voice.data")])
head=open(os.path.join(data_dir,"voice.data"),"rb").read(2000).decode("ascii","ignore")
print("\n".join(l for l in head.splitlines() if "USE_GV" in l or "SAMPLING" in l))
assert "USE_GV[MCP]:0" in head and "USE_GV[LF0]:0" in head and "USE_GV[BAP]:0" in head
f0s=[]
for f in os.listdir(os.path.join(TREINO,"data","lf0")):
    v=np.fromfile(os.path.join(TREINO,"data","lf0",f),dtype=np.float32)
    f0s.extend(np.exp(v[v>0]).tolist())
key=int(round(float(np.median(f0s)))); print("median F0 key =",key)
with open(os.path.join(voice_dir,"voice.params"),"w") as f:
    f.write(f"beta=0.35\ngain=0.8\nkey={key}\n")
rhroot=os.path.join(BASE,"rhdata")
if os.path.exists(rhroot): shutil.rmtree(rhroot)
os.makedirs(os.path.join(rhroot,"voices"))
os.symlink(os.path.join(ROOT,"toolchain","RHVoice","data","languages"),os.path.join(rhroot,"languages"))
shutil.copytree(voice_dir,os.path.join(rhroot,"voices",voice))
outdir=os.path.join(BASE,"amostras"); os.makedirs(outdir,exist_ok=True)
phrases=open(os.path.join(ROOT,"intermediario","test-phrases.txt"),encoding="utf-8").read().splitlines()
stats=[]
for i,ph in enumerate(phrases,1):
    root=Element("speak"); root.attrib["xml:lang"]="pt-BR"
    s=SubElement(root,"s"); s.text=ph
    ssml=os.path.join(outdir,f"test_{i}.ssml"); open(ssml,"wb").write(tostring(root,encoding="UTF-8"))
    raw=os.path.join(outdir,f"test_{i}.raw")
    r=subprocess.run([os.path.join(ROOT,"piloto","synth"),ssml,raw],
                     env=dict(os.environ,RHVOICE_DATA_PATH=rhroot),capture_output=True,text=True)
    x=np.fromfile(raw,np.int16); assert len(x)>12000,(i,len(x),r.stderr[:200])
    wavfile.write(os.path.join(outdir,f"test_{i}.wav"),24000,x); os.remove(raw)
    xf=x.astype(float)/32768
    stats.append({"i":i,"dur_s":round(len(x)/24000,2),"peak":round(float(np.max(np.abs(xf))),3),
                  "rms_db":round(float(20*np.log10(np.sqrt(np.mean(xf**2))+1e-9)),1),
                  "clip_pct":round(float(100*np.mean(np.abs(xf)>=0.999)),3)})
    print(stats[-1])
json.dump({"voice":voice,"key":key,"beta":0.35,"gain":0.8,"samples":stats},
          open(os.path.join(BASE,"amostras-stats.json"),"w"),indent=2)
print("export+synth done",voice,"key",key)
