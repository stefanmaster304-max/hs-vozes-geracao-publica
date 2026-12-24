#!/usr/bin/env python3
"""John piloto corpus enriquecido (mesmo metodo plano B do corpus inteiro). Jardel clone corpus inteiro (aprovado 2026-12-23 14:21 Fortaleza).
Tecnica plano B: frase-isca ("Muito bem. "), corte na pausa (80 ms,
-45 dB), 400 ms de silencio digital nas pontas. Limpeza de ambiente:
highpass 70 Hz + porta espectral suave (perfil de ruido dos quadros
mais quietos) para tirar o som de "voz gravada em casa" sem metalizar.
VoxCPM2 continuacao, cfg 2.0, 24 passos. Referencia em trabalho/
(descriptografada pelo workflow); saida em saida/ (workflow criptografa).
Logs: so ids/tempos/corte. Corte falhou: retenta 1x; persistindo,
corte_ok=false (excluido na montagem, nunca treina com isca)."""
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
rows = list(csv.DictReader(open(os.environ.get("FRASES","piloto-frases.tsv")), delimiter="\t"))
rows.sort(key=lambda r: int(r["ordem"]))
sel = rows[INICIO:INICIO + QTD]
print(f"frases ordem {INICIO}..{INICIO+len(sel)-1}", flush=True)
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
print("modelo carregado sr", sr, flush=True)

def cortar_isca(wav):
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

def limpar_ambiente(wav):
    """Porta espectral suave + highpass. Janela 1024, hop 256."""
    N, H = 1024, 256
    janela = np.hanning(N).astype(np.float64)
    x = wav.astype(np.float64)
    if len(x) < N * 4:
        return wav
    quadros = []
    for i in range(0, len(x) - N + 1, H):
        quadros.append(np.fft.rfft(x[i:i + N] * janela))
    S = np.array(quadros)                      # (T, F)
    mag = np.abs(S)
    energia = np.mean(mag ** 2, axis=1)
    limiar = np.percentile(energia, 15)
    ruido = np.median(mag[energia <= limiar], axis=0) + 1e-9
    # ganho Wiener suave com piso 0.18 (nao metaliza)
    snr = (mag ** 2) / (ruido ** 2)
    ganho = np.maximum(snr / (snr + 4.0), 0.12)
    # suaviza ganho no tempo
    if len(ganho) > 2:
        g = ganho.copy()
        g[1:-1] = (ganho[:-2] + 2 * ganho[1:-1] + ganho[2:]) / 4
        ganho = g
    freqs = np.fft.rfftfreq(N, 1 / sr)
    hp = np.clip((freqs - 40) / 60, 0.05, 1.0)  # highpass suave ~70 Hz
    ganho = ganho * hp
    Y = S * ganho
    y = np.zeros(len(x) + N)
    norm = np.zeros(len(x) + N)
    for t in range(len(Y)):
        seg = np.fft.irfft(Y[t], N) * janela
        y[t * H:t * H + N] += seg
        norm[t * H:t * H + N] += janela ** 2
    y = y[:len(x)] / np.maximum(norm[:len(x)], 1e-6)
    # preserva nivel medio da fala
    r0 = np.sqrt(np.mean(x ** 2) + 1e-12)
    r1 = np.sqrt(np.mean(y ** 2) + 1e-12)
    if r1 > 0:
        y = y * min(r0 / r1, 1.6)
    return y.astype(np.float32)

meta = {}
if os.path.exists(f"{SAIDA}/meta.json"):
    meta = json.load(open(f"{SAIDA}/meta.json"))
for r in sel:
    nome = f"jardel-{r['id']}"
    if nome in meta and os.path.exists(f"{SAIDA}/{nome}.wav"):
        continue
    t0 = time.time(); ok = False; cortado = None; corte_s = 0.0
    for tentativa in range(2):
        torch.manual_seed(20261225 + int(r["ordem"]) + tentativa * 100000)
        wav = model.generate(text=ISCA + r["texto"],
                             prompt_wav_path="trabalho/referencia.wav",
                             prompt_text=REF_TEXT,
                             reference_wav_path="trabalho/referencia.wav",
                             cfg_value=2.0, inference_timesteps=24)
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        cortado, ok, corte_s = cortar_isca(wav)
        if ok:
            break
    cortado = limpar_ambiente(cortado)
    pico = float(np.max(np.abs(cortado))) if len(cortado) else 0.0
    if pico > 0.89:
        cortado = cortado * (0.89 / pico)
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
