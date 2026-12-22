#!/usr/bin/env python3
"""Julie corpus — rota publica criptografada.
Receita aprovada intacta: VoxCPM2 continuacao, cfg 2.0, 24 passos, 2 threads.
Le referencia de trabalho/ (descriptografada pelo workflow), escreve em saida/
(o workflow criptografa e apaga os claros). Logs: so ids/tempos/picos."""
import csv, json, os, time
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(2); torch.set_num_interop_threads(1)
PASSOS = 24
INICIO = int(os.environ.get("INICIO", "600"))
QTD = int(os.environ.get("QUANTIDADE", "60"))
SAIDA = "saida"
os.makedirs(SAIDA, exist_ok=True)
REF_TEXT = open("trabalho/referencia.txt").read().strip()
rows = list(csv.DictReader(open("frases.tsv"), delimiter="\t"))
rows.sort(key=lambda r: int(r["ordem"]))
sel = rows[INICIO:INICIO+QTD]
print(f"frases ordem {INICIO}..{INICIO+len(sel)-1} passos={PASSOS}", flush=True)
t_load = time.time()
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
print("modelo carregado em", round(time.time()-t_load, 1), "sr", sr, flush=True)
meta = {}
for r in sel:
    nome = f"julie-{r['id']}"
    torch.manual_seed(20261222 + int(r["ordem"]))
    t0 = time.time()
    wav = model.generate(text=r["texto"], prompt_wav_path="trabalho/referencia.wav",
                         prompt_text=REF_TEXT, reference_wav_path="trabalho/referencia.wav",
                         cfg_value=2.0, inference_timesteps=PASSOS)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    sf.write(f"{SAIDA}/{nome}.wav", wav, sr, subtype="PCM_16")
    meta[nome] = {"texto": r["texto"], "ordem": int(r["ordem"]),
                  "duracao_s": round(len(wav)/sr, 2),
                  "tempo_s": round(time.time()-t0, 1),
                  "pico": round(float(np.max(np.abs(wav))), 4)}
    print(nome, "tempo", meta[nome]["tempo_s"], "pico", meta[nome]["pico"], flush=True)
    json.dump(meta, open(f"{SAIDA}/meta.json", "w"), ensure_ascii=False, indent=1)
print("fim", len(meta), "frases")
