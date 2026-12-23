#!/usr/bin/env python3
"""Julie plano B - amostras de teste (2026-12-23).
Gera cada frase com frase-isca inicial ("Muito bem.") para a frase alvo
nascer depois de uma pausa natural, nao no inicio do clipe (origem do
corte). Depois corta a isca na pausa, acrescenta 400 ms de silencio
digital nas duas pontas. Receita aprovada: cfg 2.0, 24 passos, 2 threads.
Referencia em trabalho/ (descriptografada pelo workflow); saida em saida/
(o workflow criptografa). Logs: so ids/tempos/picos/corte."""
import json, os, time
import numpy as np, soundfile as sf, torch
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, **k: (f if f else (lambda g: g))
torch.set_num_threads(2); torch.set_num_interop_threads(1)
FRASES = [
    "O tempo de hoje está muito bonito para passear.",
    "A casa da esquina fica perto da padaria.",
    "Você sabia que o tamanho do áudio leve importa?",
    "Eu e você vamos ao mercado e à padaria.",
    "Um dia desses a gente se encontra de novo.",
    "Isso aqui é um teste da voz nova.",
    "O menino e a menina brincavam no quintal.",
    "Amanhã de manhã eu acordo bem cedo.",
]
ISCA = "Muito bem. "
SAIDA = "saida"
os.makedirs(SAIDA, exist_ok=True)
REF_TEXT = open("trabalho/referencia.txt").read().strip()
from voxcpm import VoxCPM
model = VoxCPM.from_pretrained("VoxCPM2", load_denoiser=False, optimize=False, device="cpu")
sr = model.tts_model.sample_rate
print("modelo carregado sr", sr, flush=True)

def cortar_isca(wav):
    """Acha a primeira pausa >=150 ms abaixo de -45 dB apos 0,3 s e
    devolve o audio a partir do fim dessa pausa. (wav, ok, corte_s)"""
    win = int(sr * 0.010)
    n = len(wav) // win
    rms = np.sqrt(np.mean(wav[:n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    quieto = db < -45
    inicio_busca = int(0.3 / 0.010)
    i = inicio_busca
    while i < n:
        if quieto[i]:
            j = i
            while j < n and quieto[j]:
                j += 1
            if (j - i) * 10 >= 150 and j < n - 20:
                corte = j * win
                return wav[corte:], True, round(corte / sr, 2)
            i = j
        else:
            i += 1
    return wav, False, 0.0

meta = {}
for idx, frase in enumerate(FRASES, 1):
    nome = f"planob-{idx:02d}"
    torch.manual_seed(20261223 + idx)
    t0 = time.time()
    wav = model.generate(text=ISCA + frase, prompt_wav_path="trabalho/referencia.wav",
                         prompt_text=REF_TEXT, reference_wav_path="trabalho/referencia.wav",
                         cfg_value=2.0, inference_timesteps=24)
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    cortado, ok, corte_s = cortar_isca(wav)
    pad = np.zeros(int(sr * 0.4), dtype=np.float32)
    final = np.concatenate([pad, cortado, pad])
    sf.write(f"{SAIDA}/{nome}.wav", final, sr, subtype="PCM_16")
    meta[nome] = {"texto": frase, "corte_ok": ok, "corte_s": corte_s,
                  "duracao_s": round(len(final) / sr, 2),
                  "tempo_s": round(time.time() - t0, 1),
                  "pico": round(float(np.max(np.abs(final))), 4)}
    print(nome, "corte_ok", ok, "tempo", meta[nome]["tempo_s"], flush=True)
    json.dump(meta, open(f"{SAIDA}/meta.json", "w"), ensure_ascii=False, indent=1)
print("fim", len(meta), "frases")
