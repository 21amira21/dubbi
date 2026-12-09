"""Chant synthétique: la voix TTS (traduite) est recalée sur la mélodie de la voix d'origine.
Principe: F0 (hauteur) de la voix originale (pYIN) -> remplace le F0 de la voix TTS (WORLD),
timing étiré sur la durée exacte de la ligne originale."""
import numpy as np, librosa, pyworld as pw

SR = 22050

def load(path, sr=SR):
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float64)

def analyse(vy, start, end, sr=SR):
    seg = vy[int(start * sr):int(end * sr)]
    if len(seg) < sr * 0.25:
        return None
    f0, _, _ = librosa.pyin(seg.astype(np.float32), fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
                            sr=sr, frame_length=1024, hop_length=256)
    if np.isnan(f0).all():
        return None
    return f0, float(np.sqrt(np.mean(seg ** 2)) + 1e-9)

def sing_line(tts, f0_src, slot, ref_rms, sr=SR):
    rate = min(max(len(tts) / sr / slot, 0.5), 2.5)
    y = librosa.effects.time_stretch(tts.astype(np.float32), rate=rate).astype(np.float64)
    n = int(slot * sr)
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    f0, t = pw.harvest(y, sr, f0_floor=70, f0_ceil=900, frame_period=10.0)
    sp, ap = pw.cheaptrick(y, f0, t, sr), pw.d4c(y, f0, t, sr)
    idx = np.arange(len(f0_src)); ok = ~np.isnan(f0_src)
    src = np.interp(idx, idx[ok], f0_src[ok])                      # trous = on tient la note
    tgt = np.interp(np.linspace(0, len(src) - 1, len(f0)), idx, src)
    voiced = f0 > 0
    if voiced.any():                                               # décalage par octaves entières: même tonalité que la musique
        oct_shift = round(np.log2(np.median(f0[voiced]) / np.median(tgt)))
        tgt = tgt * (2.0 ** oct_shift)
    out = pw.synthesize(np.where(voiced, tgt, 0.0), sp, ap, sr, 10.0)
    out = out * (ref_rms / (np.sqrt(np.mean(out ** 2)) + 1e-9))   # même niveau que le chanteur d'origine
    return np.clip(out, -0.98, 0.98)
