# Resurrective Neural Persona
AI-Driven Vocal Reconstruction of a Deceased Companion (research prototype)

## Folder layout
```
jabez_ai/
├── app.py
├── dataset.json
├── requirements.txt
├── .gitignore
├── README.md
└── .streamlit/
    └── secrets.toml      <- move secrets.toml here and add your key
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opens at http://localhost:8501. Get a Gemini key at https://aistudio.google.com/apikey

## Optional voice cloning (local only)
```bash
pip install TTS
```
Then upload a consented 6-30 s voice sample in the sidebar. Without it, gTTS is used.

## Deploy on Streamlit Community Cloud
1. Push this folder to a PRIVATE GitHub repo (do not push secrets.toml).
2. https://share.streamlit.io -> New app -> select repo, branch, app.py.
3. Advanced settings -> Secrets -> paste: GOOGLE_API_KEY = "your-key"
4. Deploy.

## Notes
- Logs (chat_log.jsonl, eval_log.csv) reset on cloud restarts; collect evaluation data locally.
- Synthetic persona and synthetic voice. Not a real person. Consent required for voice samples.
