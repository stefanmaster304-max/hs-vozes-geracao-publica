#!/usr/bin/env python3
"""Measure Julie corpus: CER + first word (faster-whisper small), F0 (pyworld),
duration/peak/onset. Checkpointed jsonl, resumable. Never publishes audio."""
import csv, glob, json, os, re, sys, unicodedata
import numpy as np
from scipy.io import wavfile

ROOT = "/home/hatch/workspace/hts-voz"
BASE = os.path.join(ROOT, "jardel")
AMIGA = os.path.join(ROOT, "outras-vozes", "amiga")
OUT = os.path.join(BASE, "medicoes.jsonl")

def norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()

def lev(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]

def inventory():
    clips = {}  # id -> {path, texto}
    manifest = os.path.join(BASE, "corpus-raw", "manifest.tsv")
    if os.path.exists(manifest):
        for r in csv.DictReader(open(manifest, encoding="utf-8"), delimiter="\t"):
            for ext in (".flac", ".wav"):
                p = os.path.join(BASE, "corpus-raw", f"jardel-{r['id']}{ext}")
                if os.path.exists(p):
                    clips[r["id"]] = {"path": p, "texto": r["texto"], "src": "actions"}
                    break
        return clips
    # public encrypted shards collected
    for meta in sorted(glob.glob(os.path.join(AMIGA, "jardel", "corpus", "meta-pub*.json"))):
        for name, m in json.load(open(meta, encoding="utf-8")).items():
            cid = name.replace("jardel-", "")
            p = os.path.join(AMIGA, "jardel", "corpus", name + ".wav")
            if os.path.exists(p):
                clips.setdefault(cid, {"path": p, "texto": m["texto"], "src": "publico"})
    # private wave 1
    for meta in sorted(glob.glob(os.path.join(AMIGA, "corpus", "jardel-corpus-*", "meta.json"))):
        d = os.path.dirname(meta)
        data = json.load(open(meta, encoding="utf-8"))
        items = data.items() if isinstance(data, dict) else [(x.get("nome") or x.get("arquivo",""), x) for x in data]
        for name, m in items:
            name = os.path.splitext(os.path.basename(str(name)))[0]
            cid = name.replace("jardel-", "")
            p = os.path.join(d, name + ".wav")
            if os.path.exists(p) and isinstance(m, dict) and m.get("texto"):
                clips.setdefault(cid, {"path": p, "texto": m["texto"], "src": "privado"})
    # any remaining wavs with text from frases.tsv
    frases = {}
    for r in csv.DictReader(open(os.path.join(ROOT, "canora", "frases.tsv"), encoding="utf-8"), delimiter="\t"):
        frases[r["id"]] = r["texto"]
    for p in glob.glob(os.path.join(AMIGA, "corpus", "jardel-corpus-*", "*.wav")) + \
             glob.glob(os.path.join(AMIGA, "jardel", "corpus", "*.wav")):
        cid = os.path.splitext(os.path.basename(p))[0].replace("jardel-", "")
        if cid not in clips and cid in frases:
            clips[cid] = {"path": p, "texto": frases[cid], "src": "frases"}
    return clips

def main():
    shard = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    nshards = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    out = OUT if nshards == 1 else os.path.join(BASE, f"medicoes-{shard}.jsonl")
    clips = inventory()
    done = {}
    for p in glob.glob(os.path.join(BASE, "medicoes*.jsonl")):
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line); done[r["id"]] = r
            except Exception: pass
    print(f"shard {shard}/{nshards} inventory {len(clips)}, already measured {len(done)}", flush=True)
    items = sorted(clips.items())[shard::nshards]
    todo = [(cid, c) for cid, c in items if cid not in done]
    if not todo:
        print("nothing to measure"); return
    from faster_whisper import WhisperModel
    import pyworld as pw
    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1 if nshards>1 else 4)
    with open(out, "a", encoding="utf-8") as f:
        for n, (cid, c) in enumerate(todo, 1):
            if c["path"].endswith(".flac"):
                import soundfile as sf
                x, sr = sf.read(c["path"], dtype="int16")
            else:
                sr, x = wavfile.read(c["path"])
            if x.ndim > 1: x = x[:, 0]
            xf = x.astype(np.float64) / 32768.0
            dur = len(xf) / sr
            peak = float(np.abs(xf).max()) if len(xf) else 0.0
            onset = float(np.sqrt(np.mean(xf[:int(0.02*sr)]**2))) if len(xf) else 0.0
            # F0 median via DIO
            try:
                f0, t = pw.dio(xf, sr, f0_floor=100, f0_ceil=450, frame_period=10)
                f0 = pw.stonemask(xf, f0, t, sr)
                voiced = f0[f0 > 0]
                f0med = float(np.median(voiced)) if len(voiced) > 10 else 0.0
            except Exception:
                f0med = 0.0
            from scipy.signal import resample_poly
            x16 = resample_poly(xf, 16000, sr).astype(np.float32) if sr != 16000 else xf.astype(np.float32)
            segs, _ = model.transcribe(x16, language="pt", beam_size=1,
                                       vad_filter=False, condition_on_previous_text=False)
            hyp = " ".join(s.text for s in segs).strip()
            ref_n, hyp_n = norm(c["texto"]), norm(hyp)
            cer = lev(ref_n, hyp_n) / max(1, len(ref_n))
            ref_first = ref_n.split()[0] if ref_n.split() else ""
            hyp_first = hyp_n.split()[0] if hyp_n.split() else ""
            first_ok = bool(ref_first) and (hyp_first == ref_first or
                        (len(ref_first) >= 4 and lev(ref_first, hyp_first) <= 1))
            r = {"id": cid, "path": c["path"], "texto": c["texto"], "src": c["src"],
                 "duracao_s": round(dur, 3), "pico": round(peak, 4),
                 "onset_rms": round(onset, 4), "f0_hz": round(f0med, 1),
                 "cer": round(cer, 4), "hyp": hyp,
                 "primeira_ref": ref_first, "primeira_hyp": hyp_first,
                 "primeira_ok": first_ok}
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            if n % 50 == 0:
                print(f"{n}/{len(todo)} id={cid} cer={cer:.3f} f0={f0med:.0f} first_ok={first_ok}", flush=True)
    print("MEASURE DONE", flush=True)

if __name__ == "__main__":
    main()
