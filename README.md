# IELTS Speaking Coach

An open-source web app that helps students practice IELTS Speaking. Pick a Part 1, Part 2, or Part 3 question, record or upload your answer, and get AI feedback on your speaking.

**Live demo:** https://ielts-speaking-coach-edx1.onrender.com
(The free hosting tier sleeps when idle, so the first load may take about a minute.)

## About the maintainer

I am a new but very enthusiastic developer and a student. I built IELTS Speaking Coach as an open-source project to help fellow students practice IELTS speaking with AI feedback, and I am its primary maintainer. I am actively developing it, testing it with classmates, and improving it based on their feedback. I hope to be accepted into Codex for Open Source so I can keep building and maintaining this project for other students. If accepted, I hope to use the six months of ChatGPT Pro with Codex to keep developing and complete the project I am working on — improving the feedback quality, expanding the question bank, and making it genuinely useful for IELTS candidates everywhere.

## What it does

- 15 practice questions across IELTS Speaking Part 1, Part 2, and Part 3
- Record in the browser or upload an audio file
- Speech-to-text transcription of your answer
- AI feedback: grammar corrections, vocabulary upgrades, pronunciation tips, fluency comments, and a natural rewrite of your answer
- A practice band estimate (for practice only, not an official IELTS score)

## Tech stack

- Backend: Python + Flask (single file, app.py)
- Frontend: single-page HTML/CSS/JavaScript, browser MediaRecorder for recording
- AI: any OpenAI-compatible API provider, configured through environment variables (AI_API_KEY, AI_BASE_URL, AI_CHAT_MODEL, AI_ASR_MODEL). Without a key, the app runs in demo mode with sample feedback.

## Run locally

```bash
pip install -r requirements.txt
export AI_API_KEY=your-api-key
python app.py
# open http://127.0.0.1:5000
```

Recording requires microphone permission and works on localhost or HTTPS pages.
