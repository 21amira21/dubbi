"""Dubbi - dubbing IA (video + musique) 100% gratuit en local.
Pipeline: ffmpeg -> (Demucs) -> Whisper -> traduction -> edge-tts -> ffmpeg mix."""
import asyncio, json, os, re, shutil, subprocess, sys, threading, uuid
from pathlib import Path
import requests, uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

BASE = Path(__file__).parent
WORK = BASE / "jobs"; WORK.mkdir(exist_ok=True)
app = FastAPI()
JOBS = {}

def L(label, code, m, f, dialect=""):
    return dict(label=label, code=code, voices=dict(m=m, f=f), dialect=dialect)

LANGS = {
    "ar-tn": L("Arabe - Tounsi", "ar", "ar-TN-HediNeural", "ar-TN-ReemNeural", "Tunisian Arabic (Derja), Latin-free Arabic script"),
    "ar-dz": L("Arabe - Dziri", "ar", "ar-DZ-IsmaelNeural", "ar-DZ-AminaNeural", "Algerian Arabic (Darija)"),
    "ar-ma": L("Arabe - Maghribi", "ar", "ar-MA-JamalNeural", "ar-MA-MounaNeural", "Moroccan Arabic (Darija)"),
    "ar-ly": L("Arabe - Libi", "ar", "ar-LY-OmarNeural", "ar-LY-ImanNeural", "Libyan Arabic"),
    "ar-eg": L("Arabe - Masri", "ar", "ar-EG-ShakirNeural", "ar-EG-SalmaNeural", "Egyptian Arabic"),
    "ar-sa": L("Arabe - Sa3oudi", "ar", "ar-SA-HamedNeural", "ar-SA-ZariyahNeural", "Saudi (Gulf) Arabic"),
    "ar-lb": L("Arabe - Lebnéni", "ar", "ar-LB-RamiNeural", "ar-LB-LaylaNeural", "Lebanese Arabic"),
    "ar-msa": L("Arabe - Fos7a", "ar", "ar-SA-HamedNeural", "ar-SA-ZariyahNeural", "Modern Standard Arabic (Fusha)"),
    "en": L("English", "en", "en-US-GuyNeural", "en-US-JennyNeural"),
    "fr": L("Français", "fr", "fr-FR-HenriNeural", "fr-FR-DeniseNeural"),
    "es": L("Español", "es", "es-ES-AlvaroNeural", "es-ES-ElviraNeural"),
    "de": L("Deutsch", "de", "de-DE-ConradNeural", "de-DE-KatjaNeural"),
    "it": L("Italiano", "it", "it-IT-DiegoNeural", "it-IT-ElsaNeural"),
    "pt": L("Português", "pt", "pt-BR-AntonioNeural", "pt-BR-FranciscaNeural"),
    "tr": L("Türkçe", "tr", "tr-TR-AhmetNeural", "tr-TR-EmelNeural"),
    "ru": L("Русский", "ru", "ru-RU-DmitryNeural", "ru-RU-SvetlanaNeural"),
    "hi": L("हिन्दी", "hi", "hi-IN-MadhurNeural", "hi-IN-SwaraNeural"),
    "ja": L("日本語", "ja", "ja-JP-KeitaNeural", "ja-JP-NanamiNeural"),
    "ko": L("한국어", "ko", "ko-KR-InJoonNeural", "ko-KR-SunHiNeural"),
    "zh": L("中文", "zh-CN", "zh-CN-YunxiNeural", "zh-CN-XiaoxiaoNeural"),
}

def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} a échoué: {r.stderr[-400:]}")
    return r.stdout

def duration(p):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]).strip())

def has_video(p):
    return "video" in run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", p])

def bg_level(p):
    r = subprocess.run(["ffmpeg", "-i", str(p), "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"mean_volume: (-?[\d.]+) dB", r.stderr)
    return float(m.group(1)) if m else -99.0

def detect_dialect(segs, lang):
    key = os.getenv("ANTHROPIC_API_KEY")
    if lang != "ar" or not key:
        return ""
    sample = " ".join(s["text"] for s in segs[:8])[:600]
    try:
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=60,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"), "max_tokens": 30, "messages": [{"role": "user",
            "content": "Which Arabic variety is this (Tunisian, Algerian, Moroccan, Libyan, Egyptian, Saudi/Gulf, Levantine, Iraqi, Sudanese, or Fusha/MSA)? Reply with the label only.\n" + sample}]})
        return r.json()["content"][0]["text"].strip()
    except Exception:
        return ""

def translate(segs, tgt, mode, engine):
    texts = [s["text"] for s in segs]
    key = os.getenv("ANTHROPIC_API_KEY")
    if engine == "llm" and key:
        items = [dict(id=i, text=s["text"], seconds=round(s["end"] - s["start"], 2)) for i, s in enumerate(segs)]
        rule = ("These are SONG LYRICS: keep the same syllable count and stress pattern per line, keep rhymes if possible, keep it singable. "
                if mode == "music" else "Keep each line speakable within its duration (about 13 characters per second). ")
        prompt = (f"Translate these subtitle lines into {tgt['label']} ({tgt['dialect'] or tgt['code']}). Translate the MEANING in context, not word by word; "
                  f"natural spoken style. {rule}Reply with ONLY a JSON array of {len(items)} strings, same order.\n{json.dumps(items, ensure_ascii=False)}")
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=120,
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": os.getenv("CLAUDE_MODEL", "claude-haiku-5-5"), "max_tokens": 8000, "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        out = json.loads(re.search(r"\[.*\]", r.json()["content"][0]["text"], re.S).group(0))
        if len(out) == len(texts):
            return [str(x) for x in out]
    from deep_translator import GoogleTranslator
    return [GoogleTranslator(source="auto", target=tgt["code"]).translate(t) or t for t in texts]

async def _tts(text, voice, out):
    import edge_tts
    await edge_tts.Communicate(text, voice).save(out)

def process(jid, src, mode, target, gender, keep_bg, engine):
    j, d = JOBS[jid], WORK / jid
    def st(p, m): j.update(progress=p, message=m)
    try:
        tgt = LANGS[target]
        st(5, "Extraction audio")
        wav = d / "audio.wav"
        run(["ffmpeg", "-y", "-i", src, "-vn", "-ac", "2", "-ar", "44100", wav])
        voice, bg = wav, None
        if True:  # toujours séparer voix / musique
            st(10, "Séparation voix / fond (Demucs) - ça peut prendre du temps")
            run([sys.executable, "-m", "demucs", "-n", os.getenv("DEMUCS_MODEL", "htdemucs_ft"), "--float32", "--two-stems=vocals", "-o", d / "sep", wav])
            sd = next((d / "sep").rglob("vocals.wav")).parent
            voice, bg = sd / "vocals.wav", sd / "no_vocals.wav"
        st(35, "Transcription (Whisper)")
        from faster_whisper import WhisperModel
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = WhisperModel(os.getenv("WHISPER_MODEL", "large-v3" if dev == "cuda" else "small"), device=dev,
                             compute_type="float16" if dev == "cuda" else "int8")
        gen, info = model.transcribe(str(voice), vad_filter=True)
        segs = [dict(start=s.start, end=s.end, text=s.text.strip()) for s in gen if s.text.strip()]
        if not segs:
            raise RuntimeError("Aucune parole détectée dans le fichier.")
        kind = mode if mode in ("music", "speech") else ("music" if bg_level(bg) > -32 else "speech")
        dialect = detect_dialect(segs, info.language)
        st(55, f"Traduction ({info.language} {dialect} -> {tgt['label']})")
        for s, t in zip(segs, translate(segs, tgt, kind, engine)):
            s["dub"] = t
        st(65, "Synthèse vocale")
        vname = tgt["voices"][gender]
        total = duration(str(wav))
        filt, ins = [], []
        vy = None
        if kind == "music":
            from sing import SR, load, analyse, sing_line
            import soundfile as sf
            st(64, "Analyse de la mélodie (pYIN)")
            vy = load(voice)
        for i, s in enumerate(segs):
            mp3 = d / f"s{i}.mp3"
            asyncio.run(_tts(s["dub"], vname, str(mp3)))
            nxt = segs[i + 1]["start"] if i + 1 < len(segs) else total
            slot = max(0.4, min(nxt, s["end"] + 0.6) - s["start"])
            f, path = min(max(duration(str(mp3)) / slot, 1.0), 1.7), mp3
            if kind == "music":
                tw = d / f"t{i}.wav"
                run(["ffmpeg", "-y", "-i", mp3, "-ar", str(SR), "-ac", "1", tw])
                an = analyse(vy, s["start"], s["end"])
                if an:
                    y = sing_line(load(tw), an[0], max(0.4, s["end"] - s["start"]), an[1])
                    path = d / f"sung{i}.wav"
                    sf.write(str(path), y, SR)
                    f = 1.0
            ins += ["-i", path]
            filt.append(f"[{i}:a]atempo={f:.3f},adelay={int(s['start']*1000)}:all=1[a{i}]")
            st(65 + int(25 * (i + 1) / len(segs)), f"Synthèse vocale {i+1}/{len(segs)}")
        n = len(segs)
        labels = "".join(f"[a{i}]" for i in range(n))
        if bg:
            ins += ["-i", bg]
            filt.append(f"{labels}amix=inputs={n}:normalize=0:dropout_transition=0[v]")
            filt.append(f"[v][{n}:a]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.95[out]")
        else:
            filt.append(f"{labels}amix=inputs={n}:normalize=0:dropout_transition=0[out]")
        (d / "f.txt").write_text(";\n".join(filt))
        st(92, "Mixage final")
        video = has_video(src)
        out = d / ("result.mp4" if video else "result.mp3")
        if video:
            run(["ffmpeg", "-y", "-i", src, *ins, "-filter_complex_script", d / "f.txt", "-map", "0:v", "-map", "[out]", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "44100", "-shortest", out])
        else:
            run(["ffmpeg", "-y", *ins, "-filter_complex_script", d / "f.txt", "-map", "[out]", "-b:a", "320k", "-ar", "44100", out])
        j.update(progress=100, message="Prêt", status="done", result=out.name, video=video,
                 source_lang=info.language, dialect=dialect, kind=kind, segments=segs)
    except Exception as e:
        j.update(status="error", message=str(e))

@app.get("/")
def index():
    return FileResponse(BASE / "index.html")

@app.get("/api/languages")
def languages():
    return {k: v["label"] for k, v in LANGS.items()}

@app.post("/api/dub")
async def dub(file: UploadFile = File(...), mode: str = Form("auto"), target: str = Form("en"),
              gender: str = Form("m"), keep_bg: bool = Form(True), engine: str = Form("google")):
    if target not in LANGS:
        raise HTTPException(400, "Langue inconnue")
    jid = uuid.uuid4().hex[:10]
    d = WORK / jid; d.mkdir()
    src = d / ("input" + Path(file.filename or "x.mp4").suffix)
    with open(src, "wb") as f:
        shutil.copyfileobj(file.file, f)
    JOBS[jid] = dict(status="running", progress=0, message="En attente")
    threading.Thread(target=process, args=(jid, str(src), mode, target, gender, keep_bg, engine), daemon=True).start()
    return {"id": jid}

@app.get("/api/job/{jid}")
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404)
    return JOBS[jid]

@app.get("/api/result/{jid}")
def result(jid: str):
    j = JOBS.get(jid)
    if not j or j.get("status") != "done":
        raise HTTPException(404)
    return FileResponse(WORK / jid / j["result"], filename="dubbed_" + j["result"])

if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
