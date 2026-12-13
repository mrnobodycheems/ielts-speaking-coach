# IELTS Speaking Coach

An open-source web app that helps students practice IELTS Speaking. Pick a Part 1, Part 2, or Part 3 question, record or upload your answer, and get AI feedback on your speaking.

**Live demo:** https://ielts-speaking-coach-edx1.onrender.com
(The free hosting tier sleeps when idle, so the first load may take about a minute.)

## About the maintainer

I am a new but very enthusiastic developer and a student. I built IELTS Speaking Coach as an open-source project to help fellow students practice IELTS speaking with AI feedback, and I am its primary maintainer. I am actively developing it, testing it with classmates, and improving it based on their feedback. I hope to be accepted into Codex for Open Source so I can keep building and maintaining this project for other students. If accepted, I hope to use the six months of ChatGPT Pro with Codex to keep developing and complete the project I am working on — improving the feedback quality, expanding the question bank, and making it genuinely useful for IELTS candidates everywhere.

## Features

- Real IELTS Speaking Part 1, Part 2, and Part 3 questions with official IELTS timings: Part 1 is 4–5 minutes of short everyday answers, Part 2 gives 1 minute to prepare and 1–2 minutes to speak (the examiner stops you at 2 minutes), and Part 3 is 4–5 minutes of discussion.
- Part 2 preparation countdown and notes box, just like the real test.
- Record in the browser or upload an audio file.
- Per-part recording retention: each part keeps its own question, recording, timer, and feedback when you switch tabs, so your Part 1 answer is still there when you come back from Part 2. Picking a new question within a part clears that part so each answer starts fresh.
- Download your recording after each answer.
- AI feedback: a transcript of your answer, pronunciation tips, grammar corrections, vocabulary upgrades, a natural rewrite, fluency comments, and a practice band estimate (for practice only, not an official IELTS score).
- Practice history saved in your browser.
- A pixel-grid UI with a particle trail that hugs the tip of your cursor.

## Tech stack

- Backend: Python + Flask (single file, app.py)
- Frontend: single-page HTML/CSS/JavaScript, browser MediaRecorder for recording
- AI: any OpenAI-compatible API provider, configured through environment variables (AI_API_KEY, AI_BASE_URL, AI_CHAT_MODEL, AI_ASR_MODEL). Without a key, the app runs in demo mode with sample feedback.

## Setup

Clone the repo, install the dependencies, set your own API key, and run the app:

```bash
git clone https://github.com/mrnobodycheems/ielts-speaking-coach.git
cd ielts-speaking-coach
pip install -r requirements.txt
export AI_API_KEY=your-own-api-key
python app.py
# open http://127.0.0.1:5000
```

- `AI_API_KEY` is required for real feedback. Without it, the app runs in demo mode with sample feedback.
- Optional: set `AI_BASE_URL`, `AI_CHAT_MODEL`, and `AI_ASR_MODEL` to use an OpenAI-compatible provider such as Groq.
- **Never commit your API key to git.** Each user must use their own key, supplied only through environment variables.

Recording requires microphone permission and works on localhost or HTTPS pages.
