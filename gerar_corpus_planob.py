#!/usr/bin/env python3
"""Julie plano B corpus inteiro (aprovado Jardel 2026-12-23 09:24 Fortaleza).
Cada frase nasce apos frase-isca ("Muito bem. "), corta-se a isca na pausa
(limiar 80 ms, -45 dB), acrescentam-se 400 ms de silencio digital nas pontas.
Receita aprovada: VoxCPM2 continuacao, cfg 2.0, 24 passos, 2 threads.
Referencia em trabalho/ (descriptografada pelo workflow); saida em saida/
(o workflow criptografa). Logs: so ids/tempos/corte. Se o corte falhar,
retenta 1x com outra seed; persistindo, salva com corte_ok=false (excluido
depois na montagem do corpus, nunca treina com isca)."""
import csv, json, os, time
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(2); torch.set_num_interop_threads(1)
INICIO = int(os.environ.get("INICIO", "0"))
QTD = int(os.environ.get("QUANTIDADE", "120"))
ISCA = "Muito bem. "
SAIDA = "saida"
os.makedirs(SAIDA, exist_ok=True)
REF_TEXT = open("trabalho/referencia.txt").read().strip()
rows = list(csv.DictReader(open("frases.tsv"), delimiter="\t"))
rows.sort(key=lambda r: int(r["ordem"]))
sel = rows[INICIO:INICIO + QTD]
print(f"frases ordem {INICIO}..{INICIO+len(sel)-1}", flush=True)
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
print("modelo carregado sr", sr, flush=True)

def cortar_isca(wav):
    """Primeira pausa >=80 ms abaixo de -45 dB apos 0,3 s; devolve audio
    a partir do fim da pausa. (wav, ok, corte_s)"""
    win = int(sr * 0.010)
    n = len(wav) // win
    rms = np.sqrt(np.mean(wav[:n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    quieto = db < -45
    i = int(0.3 / 0.010)
    while i < n:
        if quieto[i]:
            j = i
            while j < n and quieto[j]:
                j += 1
            if (j - i) * 10 >= 80 and j < n - 20:
                corte = j * win
                return wav[corte:], True, round(corte / sr, 2)
            i = j
        else:
            i += 1
    return wav, False, 0.0

meta = {}
if os.path.exists(f"{SAIDA}/meta.json"):
    meta = json.load(open(f"{SAIDA}/meta.json"))
for r in sel:
    nome = f"julie-{r['id']}"
    if nome in meta and os.path.exists(f"{SAIDA}/{nome}.wav"):
        continue
    t0 = time.time(); ok = False; cortado = None; corte_s = 0.0
    for tentativa in range(2):
        torch.manual_seed(20261224 + int(r["ordem"]) + tentativa * 100000)
        wav = model.generate(text=ISCA + r["texto"],
                             prompt_wav_path="trabalho/referencia.wav",
                             prompt_text=REF_TEXT,
                             reference_wav_path="trabalho/referencia.wav",
                             cfg_value=2.0, inference_timesteps=24)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        cortado, ok, corte_s = cortar_isca(wav)
        if ok:
            break
    pad = np.zeros(int(sr * 0.4), dtype=np.float32)
    final = np.concatenate([pad, cortado, pad])
    sf.write(f"{SAIDA}/{nome}.wav", final, sr, subtype="PCM_16")
    meta[nome] = {"texto": r["texto"], "ordem": int(r["ordem"]),
                  "corte_ok": ok, "corte_s": corte_s,
                  "duracao_s": round(len(final) / sr, 2),
                  "tempo_s": round(time.time() - t0, 1),
                  "pico": round(float(np.max(np.abs(final))), 4)}
    print(nome, "corte_ok", ok, "tempo", meta[nome]["tempo_s"], flush=True)
    json.dump(meta, open(f"{SAIDA}/meta.json", "w"), ensure_ascii=False, indent=1)
print("fim", len(meta), "frases corte_ok",
      sum(1 for m in meta.values() if m["corte_ok"]))
