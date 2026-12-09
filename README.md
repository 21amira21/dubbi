# Dubbi - dubbing IA (MP3 / MP4)

Upload un MP3 ou un MP4 -> séparation voix/musique (Demucs) -> transcription + détection de langue (Whisper)
-> traduction -> voix (edge-tts), chantée sur la mélodie d'origine pour les chansons -> MP3 (si MP3) ou MP4 (si MP4).

## 1. Mettre le code sur GitHub
Méthode facile (sans git): github.com -> New repository -> nom `dubbi` (Public) -> "uploading an existing file"
-> glisse TOUS les fichiers de ce dossier (y compris `.devcontainer`) -> Commit.

Méthode terminal:
    cd dubbi
    git init
    git add .
    git commit -m "Dubbi"
    git branch -M main
    git remote add origin https://github.com/TON_USER/dubbi.git
    git push -u origin main

## 2. Lancer l'application (choisis UNE option)
A) Google Colab (GPU gratuit, la meilleure qualité): ouvre `Dubbi_Colab.ipynb` dans Colab, mets ton URL GitHub
   dans la variable REPO, active GPU (Exécution > Modifier le type d'exécution > T4), lance les cellules.
B) GitHub Codespaces (CPU, sans installation): sur ton repo: Code > Codespaces > Create. Quand c'est prêt:
   `python app.py` puis ouvre le port 8000.
C) Ton PC: installe Python 3.10+ et FFmpeg, puis `pip install -r requirements.txt` et `python app.py`
   -> http://127.0.0.1:8000

## Options (variables d'environnement)
- ANTHROPIC_API_KEY : traduction contextuelle + détection du dialecte arabe.
- DEMUCS_MODEL=htdemucs_ft (défaut, meilleure qualité) ou htdemucs (plus rapide sur CPU).
- WHISPER_MODEL=large-v3 (défaut sur GPU) ou small / medium.

## Limites
- Voix de synthèse (pas de clonage du timbre du chanteur).
- Chant calé par ligne, pas par syllabe. Pas de lipsync.
