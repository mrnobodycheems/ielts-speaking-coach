#!/usr/bin/env python3
"""IELTS Speaking Coach

Merry Shipmas hackathon MVP.
Record/upload audio -> speech-to-text (ASR) -> an LLM gives speaking feedback
(pronunciation tips, grammar, vocabulary, a more natural version, fluency,
and a practice band estimate).

Works with any OpenAI-compatible API provider (OpenAI, Nebius Token Factory,
Groq, SiliconFlow, etc.), configured through environment variables:
- AI_API_KEY: API key (falls back to OPENAI_API_KEY if unset)
- AI_BASE_URL: API endpoint; unset = OpenAI's official default
- AI_CHAT_MODEL: chat model for feedback, default gpt-4o-mini
- AI_ASR_MODEL: speech model for transcription, default whisper-1

The API key is only read from environment variables. Never put a key in code
or commit one to git. Without a key the app runs in demo mode and returns
sample feedback, which is handy for testing the interface first.
"""

import json
import os
import tempfile

from flask import Flask, jsonify, render_template_string, request
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # upload limit: 25MB

# ---------------------------------------------------------------- Question bank
# part: 1/2/3, topic: topic label, question: the IELTS question
QUESTIONS = [
    # ---- Part 1: everyday topics, short answers
    {"part": 1, "topic": "Study", "question": "What are you studying in computer science right now, and why did you choose it?"},
    {"part": 1, "topic": "Study habits", "question": "Do you prefer studying alone or with friends, and why?"},
    {"part": 1, "topic": "Hometown", "question": "Where is your hometown, and what is it famous for?"},
    {"part": 1, "topic": "Hobbies", "question": "What do you usually do in your free time?"},
    {"part": 1, "topic": "Technology", "question": "How often do you use your phone every day, and what do you use it for?"},
    {"part": 1, "topic": "Food", "question": "What kind of food do you like most, and why?"},
    # ---- Part 2: cue card, speak for 1-2 minutes
    {"part": 2, "topic": "Person", "question": "Describe a person who has influenced you a lot. You should say who this person is, how you know them, what they did, and explain why they influenced you."},
    {"part": 2, "topic": "Place", "question": "Describe a place you would like to visit in the future. You should say where it is, how you know about it, what you would do there, and explain why you want to visit it."},
    {"part": 2, "topic": "Experience", "question": "Describe a time when you learned something new. You should say what you learned, when and where you learned it, how you learned it, and explain how you felt about it."},
    {"part": 2, "topic": "Object", "question": "Describe a piece of technology you use every day. You should say what it is, when you got it, how you use it, and explain why it is important to you."},
    {"part": 2, "topic": "Goal", "question": "Describe a goal you want to achieve in the next few years. You should say what the goal is, why you set it, what you need to do, and explain how you will feel when you achieve it."},
    # ---- Part 3: abstract discussion
    {"part": 3, "topic": "Education", "question": "Do you think online learning will replace traditional classrooms in the future? Why or why not?"},
    {"part": 3, "topic": "Technology & society", "question": "How has artificial intelligence changed the way people work and study?"},
    {"part": 3, "topic": "City life", "question": "What are the advantages and disadvantages of living in a big city?"},
    {"part": 3, "topic": "Environment", "question": "What can ordinary people do to protect the environment in their daily lives?"},
]

# ---------------------------------------------------------------- Demo-mode sample
DEMO_FEEDBACK = {
    "transcript": (
        "I am study computer science, and right now I focus on programming and networks. "
        "I choose it because I like solve real problems with code, and I want understand how "
        "computers and the internet actually work. In future, I hope build useful software and "
        "keep improve my English so I can study and work with people from other countries."
    ),
    "pronunciation_tips": [
        "think /θ/: touch the tip of your tongue lightly between your upper teeth and blow — don't say /s/ or /t/.",
        "very /v/: bite your lower lip gently with your upper teeth, and keep it distinct from /w/ (very is not wary).",
        "Don't swallow final consonants: let the -ed in worked and helped come out lightly.",
        "Stress the content words — COMputer, proGRAMming, NETworks — to give your sentences rhythm.",
    ],
    "grammar": [
        {"original": "I am study computer science", "corrected": "I am studying computer science",
         "explanation": "After the verb be, use the -ing form to show an action in progress."},
        {"original": "I choose it because I like solve real problems", "corrected": "I chose it because I like solving real problems",
         "explanation": "Choosing your major happened in the past, so use chose; after like, use the -ing form solving."},
        {"original": "I want understand how computers work", "corrected": "I want to understand how computers work",
         "explanation": "Want needs to before the base verb."},
        {"original": "In future, I hope build useful software", "corrected": "In the future, I hope to build useful software",
         "explanation": "In the future is a fixed phrase, and hope also needs to before the verb."},
    ],
    "vocabulary": [
        {"original": "focus on programming", "better": "specialize in programming / concentrate on software development"},
        {"original": "useful software", "better": "software that solves real-world problems"},
        {"original": "keep improve my English", "better": "keep improving my English / continue to develop my English skills"},
    ],
    "better_version": (
        "I'm studying computer science, and right now I'm focusing on programming and networks. "
        "I chose it because I enjoy solving real problems with code, and I want to understand how "
        "computers and the internet actually work. In the future, I hope to build software that "
        "people find genuinely useful, and to keep improving my English so I can study and work "
        "with people from other countries."
    ),
    "fluency": "Overall easy to follow, and you use linking words (because, so), which is a good habit. The main issue is frequent verb-form errors, which interrupt the listener's understanding; your pace is fine and pauses are few. Stabilize your tenses and to-do structures first, and your fluency will improve noticeably.",
    "band_estimate": "5.5–6.0 (practice estimate, not an official score)",
    "encouragement": "Your content is complete and your logic is clear — small grammar errors are what's holding you back. Fix the four points above and record again; you'll hear a clear difference.",
}

FEEDBACK_SYSTEM_PROMPT = """You are an experienced IELTS Speaking examiner giving practice feedback to an IELTS student.
You will receive the IELTS question and a transcript of the student's spoken answer (from speech recognition, so minor transcription errors are possible — do not blame the student for obvious ASR mistakes).

Respond ONLY with a JSON object with exactly these fields:
- "pronunciation_tips": list of strings in English. Based on words in the transcript that IELTS candidates commonly mispronounce (e.g. /θ/, /v/ vs /w/, final consonants, -ed endings, word stress), give concrete tips. 3-5 items.
- "grammar": list of objects {"original": "...", "corrected": "...", "explanation": "explanation in English"}. Pick the most important grammar mistakes (max 5). If none, empty list.
- "vocabulary": list of objects {"original": "...", "better": "..."}. Suggest more natural or higher-level word choices (max 4).
- "better_version": a natural, fluent rewrite of the student's answer at Band 7 level, keeping their ideas and roughly the same length.
- "fluency": one short paragraph in English about fluency and coherence.
- "band_estimate": a string like "6.0–6.5 (practice estimate, not an official score)". Be honest but encouraging; a short answer cannot score high.
- "encouragement": one or two sentences in English, specific and warm.

Write all explanations in English. Keep examples in English."""

FEEDBACK_LANGUAGES = {
    "en": "English",
    "zh": "Simplified Chinese",
    "ja": "Japanese",
    "es": "Spanish",
    "de": "German",
    "ko": "Korean",
}


def feedback_prompt(language):
    name = FEEDBACK_LANGUAGES.get(language, "English")
    if language == "en" or name == "English":
        return FEEDBACK_SYSTEM_PROMPT
    return FEEDBACK_SYSTEM_PROMPT + f"""

Language requirement: write every explanatory text bilingually.
For each pronunciation tip, each grammar explanation, the fluency
paragraph, and the encouragement: first write it in {name}, then on a
new line write the same content in English prefixed with "EN: ".
Keep "original", "corrected", vocabulary items, and "better_version"
in English only. Do not duplicate anything in English twice."""


def get_ai_config():
    """Read the AI provider config from environment variables.

    Supports any OpenAI-compatible endpoint:
    - AI_API_KEY takes priority; falls back to OPENAI_API_KEY (legacy config)
    - AI_BASE_URL unset = OpenAI's official default endpoint; set it to use
      another provider (e.g. Nebius Token Factory, Groq, SiliconFlow)
    - AI_CHAT_MODEL / AI_ASR_MODEL unset = OpenAI default model names; when
      switching providers, set them to that provider's model names
    """
    api_key = (
        os.environ.get("AI_API_KEY", "").strip()
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    base_url = os.environ.get("AI_BASE_URL", "").strip() or None
    chat_model = os.environ.get("AI_CHAT_MODEL", "").strip() or "gpt-4o-mini"
    asr_model = os.environ.get("AI_ASR_MODEL", "").strip() or "whisper-1"
    return {
        "api_key": api_key,
        "base_url": base_url,
        "chat_model": chat_model,
        "asr_model": asr_model,
    }


def get_ai_client(config):
    """Build a client only when a key exists; otherwise return None (demo mode)."""
    if not config["api_key"]:
        return None
    from openai import OpenAI

    kwargs = {"api_key": config["api_key"]}
    if config["base_url"]:
        kwargs["base_url"] = config["base_url"]
    return OpenAI(**kwargs)


# ---------------------------------------------------------------- Front-end page
# The single-page HTML is embedded here (flat file layout, easy to create via
# the GitHub web editor — no templates/ folder needed). It keeps the Jinja
# expressions for the demo-mode notice and the question bank JSON.
INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IELTS Speaking Coach</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Space+Grotesk:wght@400;500;700&family=IBM+Plex+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #eef1fb; --card: #ffffff; --ink: #17203a; --muted: #55617d;
    --accent: #2563eb; --accent-dark: #1d4ed8; --accent-soft: #dbe7ff;
    --amber: #f5b301; --red: #d92d20; --good: #067647;
    --warn-bg: #fffaeb; --warn-ink: #b54708;
    --shadow: 6px 6px 0 var(--ink);
    --shadow-sm: 4px 4px 0 var(--ink);
  }
  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0; color: var(--ink);
    font-family: "Space Grotesk", -apple-system, "Segoe UI", Roboto, Arial, sans-serif;
    line-height: 1.6;
    background-color: var(--bg);
    background-image:
      linear-gradient(rgba(37, 99, 235, .10) 1px, transparent 1px),
      linear-gradient(90deg, rgba(37, 99, 235, .10) 1px, transparent 1px),
      linear-gradient(rgba(37, 99, 235, .05) 1px, transparent 1px),
      linear-gradient(90deg, rgba(37, 99, 235, .05) 1px, transparent 1px);
    background-size: 96px 96px, 96px 96px, 24px 24px, 24px 24px;
  }
  #fxCanvas {
    position: fixed; inset: 0; width: 100%; height: 100%;
    pointer-events: none; z-index: 999;
  }
  .wrap { max-width: 760px; margin: 0 auto; padding: 24px 16px 56px; }
  header { text-align: center; padding: 22px 0 4px; }
  .logo-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 56px; height: 56px; margin-bottom: 14px;
    background: var(--accent); color: #fff;
    border: 3px solid var(--ink); box-shadow: var(--shadow-sm);
    font-family: "Press Start 2P", monospace; font-size: 18px;
  }
  header h1 {
    font-family: "Press Start 2P", monospace;
    font-size: clamp(17px, 4.6vw, 26px); line-height: 1.55;
    margin: 0 0 10px; letter-spacing: .5px;
  }
  header h1 .hl { color: var(--accent); }
  header p { margin: 0 auto; color: var(--muted); font-size: 15px; max-width: 520px; }
  .pixel-rule {
    height: 8px; margin: 20px auto 0; max-width: 280px;
    background-image: repeating-linear-gradient(90deg,
      var(--accent) 0 12px, transparent 12px 18px,
      var(--amber) 18px 30px, transparent 30px 36px);
  }
  .demo-notice {
    background: var(--warn-bg); color: var(--warn-ink);
    border: 3px solid var(--ink); box-shadow: var(--shadow-sm);
    padding: 12px 16px; font-size: 14px; margin: 20px 0 0; font-weight: 500;
  }
  .card {
    background: var(--card); border: 3px solid var(--ink);
    box-shadow: var(--shadow); padding: 20px; margin-top: 22px;
    transition: transform .12s ease, box-shadow .12s ease;
  }
  .card:hover { transform: translate(-1px, -1px); box-shadow: 7px 7px 0 var(--ink); }
  .card-title {
    font-family: "Press Start 2P", monospace; font-size: 13px;
    line-height: 1.7; margin: 0 0 14px;
  }
  .card-title .sq { color: var(--accent); }
  .tabs { display: flex; gap: 10px; }
  .tab {
    flex: 1; padding: 12px 4px; cursor: pointer;
    border: 3px solid var(--ink); background: #fff;
    box-shadow: var(--shadow-sm);
    font-family: "IBM Plex Mono", monospace; font-size: 13px; font-weight: 600;
    color: var(--muted);
    transition: transform .08s ease, box-shadow .08s ease, background .12s ease, color .12s ease;
  }
  .tab:hover { transform: translate(-1px, -1px); box-shadow: 5px 5px 0 var(--ink); color: var(--ink); }
  .tab:active { transform: translate(3px, 3px); box-shadow: 1px 1px 0 var(--ink); }
  .tab.active { background: var(--accent); color: #fff; }
  .topic {
    display: inline-block; margin-top: 18px; padding: 2px 10px;
    background: var(--accent-soft); border: 2px solid var(--ink);
    font-family: "IBM Plex Mono", monospace; font-size: 12px; font-weight: 600;
    text-transform: uppercase; letter-spacing: .6px;
  }
  .question { font-size: 20px; font-weight: 700; margin: 12px 0; line-height: 1.45; }
  .hint { color: var(--muted); font-size: 14px; margin: 0 0 14px; }
  button {
    font: inherit; font-weight: 600; cursor: pointer;
    border: 3px solid var(--ink); background: #fff; color: var(--ink);
    padding: 11px 18px; box-shadow: var(--shadow-sm);
    transition: transform .08s ease, box-shadow .08s ease, background .12s ease;
  }
  button:hover:not(:disabled) { transform: translate(-1px, -1px); box-shadow: 5px 5px 0 var(--ink); }
  button:active:not(:disabled) { transform: translate(3px, 3px); box-shadow: 1px 1px 0 var(--ink); }
  button:disabled { opacity: .45; cursor: not-allowed; box-shadow: 2px 2px 0 var(--ink); }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover:not(:disabled) { background: var(--accent-dark); }
  .btn-record { background: var(--red); color: #fff; }
  .row { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; margin-top: 14px; }
  .timer {
    font-family: "IBM Plex Mono", monospace; font-variant-numeric: tabular-nums;
    font-size: 20px; font-weight: 600; min-width: 72px;
    border: 3px solid var(--ink); background: var(--ink); color: #7ee2a8;
    text-align: center; padding: 4px 8px;
  }
  .recording-dot { color: var(--red); animation: blink 1s steps(2, start) infinite; }
  @keyframes blink { 50% { opacity: .2; } }
  audio { width: 100%; margin-top: 14px; }
  .download-link {
    display: inline-block; font-weight: 600; text-decoration: none;
    border: 3px solid var(--ink); background: #fff; color: var(--ink);
    padding: 9px 16px; box-shadow: var(--shadow-sm);
  }
  .upload { font-size: 14px; color: var(--muted); margin-top: 16px; }
  .upload input { font: inherit; font-size: 13px; margin-top: 6px; max-width: 100%; }
  #prepNotes {
    width: 100%; box-sizing: border-box; margin-top: 12px; padding: 10px 12px;
    font: inherit; font-size: 14px; color: var(--ink); background: #fff;
    border: 3px solid var(--ink); box-shadow: var(--shadow-sm); resize: vertical;
  }
  .error { color: #b42318; font-size: 14px; font-weight: 500; margin-top: 12px; min-height: 1em; }
  .loading { color: var(--muted); font-size: 14px; margin-top: 10px; font-family: "IBM Plex Mono", monospace; }
  .result h2 {
    font-family: "Press Start 2P", monospace; font-size: 11px;
    line-height: 1.8; margin: 22px 0 8px;
  }
  .result h2:first-child { margin-top: 0; }
  .result h2 .sq { color: var(--accent); }
  .result ul { margin: 6px 0; padding-left: 20px; }
  .result li { margin: 5px 0; }
  .transcript, .better {
    background: #f2f5ff; border: 2px solid var(--ink);
    box-shadow: 3px 3px 0 var(--ink);
    padding: 12px 14px; font-size: 15px;
  }
  .strike { text-decoration: line-through; color: #b42318; }
  .fixed { color: var(--good); font-weight: 700; }
  .explain { color: var(--muted); font-size: 14px; }
  .band {
    display: inline-block; background: var(--amber); color: var(--ink);
    border: 3px solid var(--ink); box-shadow: var(--shadow-sm);
    padding: 6px 16px; font-weight: 700; font-size: 17px;
    font-family: "IBM Plex Mono", monospace;
  }
  .history-item { border-top: 2px dashed #c3cbe0; padding: 10px 0; font-size: 14px; }
  .history-item:first-of-type { border-top: none; }
  .history-meta { color: var(--muted); font-size: 13px; font-family: "IBM Plex Mono", monospace; }
  .steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  .step, .feature, .tip {
    border: 3px solid var(--ink); background: #fbfcff;
    box-shadow: var(--shadow-sm); padding: 14px;
    transition: transform .1s ease, box-shadow .1s ease;
  }
  .step:hover, .feature:hover, .tip:hover {
    transform: translate(-2px, -2px); box-shadow: 6px 6px 0 var(--ink);
  }
  .step-num {
    display: inline-flex; align-items: center; justify-content: center;
    width: 30px; height: 30px; margin-bottom: 10px;
    background: var(--accent); color: #fff; border: 2px solid var(--ink);
    font-family: "Press Start 2P", monospace; font-size: 12px;
  }
  .step h3, .feature h3, .tip h3 { margin: 0 0 6px; font-size: 15px; }
  .step p, .feature p, .tip p { margin: 0; color: var(--muted); font-size: 14px; }
  .features { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; }
  .feature .tag {
    display: inline-block; margin-bottom: 8px; padding: 1px 8px;
    background: var(--accent-soft); border: 2px solid var(--ink);
    font-family: "IBM Plex Mono", monospace; font-size: 11px; font-weight: 600;
    text-transform: uppercase; letter-spacing: .5px;
  }
  .tips { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  .tip h3 { font-family: "IBM Plex Mono", monospace; font-size: 13px; text-transform: uppercase; letter-spacing: .5px; }
  details.faq {
    border: 3px solid var(--ink); background: #fbfcff;
    box-shadow: var(--shadow-sm); margin-top: 12px;
  }
  details.faq summary {
    cursor: pointer; font-weight: 700; padding: 13px 16px; list-style: none;
  }
  details.faq summary::-webkit-details-marker { display: none; }
  details.faq summary::before { content: "▸ "; color: var(--accent); }
  details.faq[open] summary::before { content: "▾ "; }
  details.faq p { margin: 0; padding: 0 16px 14px; color: var(--muted); font-size: 14px; }
  footer {
    text-align: center; color: var(--muted); font-size: 13px; margin-top: 34px;
    font-family: "IBM Plex Mono", monospace;
  }
  [hidden] { display: none !important; }
  .xmas-side {
    position: fixed; top: 0; bottom: 0; width: 54px; z-index: 1;
    pointer-events: none;
    background:
      radial-gradient(circle at 27px 18px, #f5b301 0 6px, transparent 7px),
      radial-gradient(circle at 14px 58px, #d92d20 0 6px, transparent 7px),
      radial-gradient(circle at 40px 98px, #2563eb 0 6px, transparent 7px),
      radial-gradient(circle at 27px 138px, #ffffff 0 5px, transparent 6px),
      repeating-linear-gradient(45deg, #166534 0 10px, #15803d 10px 20px);
    background-size: 54px 160px, 54px 160px, 54px 160px, 54px 160px, 54px 54px;
    border-right: 3px solid var(--ink);
  }
  .xmas-side.right { right: 0; border-right: none; border-left: 3px solid var(--ink); }
  .xmas-side.left { left: 0; }
  @media (max-width: 1100px) { .xmas-side { display: none; } }
  #eggOverlay {
    position: fixed; inset: 0; z-index: 50; display: none;
    align-items: center; justify-content: center;
    background: rgba(23, 32, 58, .82);
  }
  #eggOverlay.show { display: flex; }
  .egg-card {
    background: #fff; border: 4px solid var(--ink); box-shadow: 8px 8px 0 var(--ink);
    padding: 28px 36px; text-align: center; max-width: 90vw;
  }
  .egg-frog { font-size: 110px; line-height: 1.1; animation: eggLaugh .28s ease-in-out infinite alternate; }
  @keyframes eggLaugh {
    from { transform: translateY(0) rotate(-4deg) scale(1); }
    to { transform: translateY(-14px) rotate(4deg) scale(1.06); }
  }
  .egg-text { font-family: "Press Start 2P", monospace; font-size: 14px; margin: 14px 0; }
  @media (max-width: 560px) {
    .steps, .tips { grid-template-columns: 1fr; }
    .tabs { gap: 8px; }
    .tab { font-size: 12px; padding: 12px 2px; }
    .card { padding: 16px; box-shadow: 4px 4px 0 var(--ink); }
    .question { font-size: 18px; }
    button { padding: 12px 16px; }
  }
  @media (prefers-reduced-motion: reduce) {
    html { scroll-behavior: auto; }
    *, *::before, *::after { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<canvas id="fxCanvas" aria-hidden="true"></canvas>
<div class="xmas-side left" aria-hidden="true"></div>
<div class="xmas-side right" aria-hidden="true"></div>
<div id="eggOverlay" role="dialog" aria-label="Easter egg">
  <div class="egg-card">
    <div class="egg-frog" aria-hidden="true">🐸</div>
    <div class="egg-text" id="eggTitle">OH HO HO HO!</div>
    <p id="eggBody">You found the laughing frog. Now back to speaking practice!</p>
    <button id="eggClose" type="button">Close</button>
  </div>
</div>
<div class="wrap">
  <header>
    <div class="logo-badge" aria-hidden="true">IS</div>
    <h1>IELTS<br><span class="hl">SPEAKING</span> COACH</h1>
    <p>Record an answer to a real IELTS question and get AI feedback on pronunciation, grammar, and vocabulary — in seconds, for IELTS candidates everywhere.</p>
    <div class="pixel-rule" aria-hidden="true"></div>
    <p style="margin:14px auto 0;text-align:center"><a class="download-link" href="https://github.com/mrnobodycheems/ielts-speaking-coach" target="_blank" rel="noopener">★ Welcome to my GitHub — star this project</a></p>
    <p style="margin:14px auto 0;text-align:center">
      <label for="langSelect"><strong>Feedback language</strong></label>
      <select id="langSelect" style="font:inherit;font-weight:600;padding:8px 10px;border:3px solid var(--ink);background:#fff;color:var(--ink)">
        <option value="en">English</option>
        <option value="zh">简体中文</option>
        <option value="ja">日本語</option>
        <option value="es">Español</option>
        <option value="de">Deutsch</option>
        <option value="ko">한국어</option>
      </select>
    </p>
    <p id="langHint" style="margin:8px auto 0;text-align:center;font-size:14px">Please choose your feedback language before you start the test.</p>
    <p style="margin:14px auto 0;text-align:center"><button id="themeBtn" type="button">🎨 Theme: Blue</button></p>
  </header>

  {% if demo_mode %}
  <div class="demo-notice">Demo mode: no AI API key is configured on the server yet, so submitting returns sample feedback. Configure a key to analyze your own recordings.</div>
  {% endif %}

  <section class="card">
    <div class="tabs" role="tablist">
      <button class="tab active" data-part="1">Part 1 Everyday</button>
      <button class="tab" data-part="2">Part 2 Cue card</button>
      <button class="tab" data-part="3">Part 3 Discussion</button>
    </div>
    <div><span class="topic" id="topic"></span></div>
    <p class="question" id="question"></p>
    <p class="hint" id="partHint"></p>
        <button id="newQuestion" type="button">▸ New question</button>
    <div id="prepBox" hidden>
      <p class="hint" style="margin:14px 0 0">Part 2 prep: you get 1 minute to think, like the real test. Start the countdown, jot key words, then record when you are ready.</p>
      <div class="row">
        <button id="prepBtn" type="button">▶ Start 1-minute prep</button>
        <span class="timer" id="prepTimer">01:00</span>
      </div>
      <textarea id="prepNotes" rows="3" placeholder="Notes: key words only, not full sentences…"></textarea>
    </div>
  </section>

  <section class="card">
    <div class="row" style="margin-top:0">
      <button id="recordBtn" class="btn-record" type="button">● Start recording</button>
      <span class="timer" id="timer">00:00</span>
      <span id="recState"></span>
    </div>
    <audio id="playback" controls hidden></audio>
    <div class="row" id="downloadRow" hidden>
      <a id="downloadLink" class="download-link" href="#" download="recording.webm">⬇ Download this recording</a>
    </div>
    <div class="upload">
      Can't record? Upload an audio file instead:<br>
      <input type="file" id="fileInput" accept="audio/*">
    </div>
    <div class="row">
      <button id="submitBtn" class="btn-primary" type="button" disabled>Get feedback</button>
      <span class="loading" id="loading" hidden>Listening to your recording and preparing feedback, just a few seconds…</span>
    </div>
    <div class="error" id="error"></div>
  </section>

  <section class="card result" id="result" hidden>
    <h2><span class="sq">■</span> Your answer (transcript)</h2>
    <div class="transcript" id="rTranscript"></div>
    <h2><span class="sq">■</span> Pronunciation tips</h2>
    <ul id="rPronunciation"></ul>

    <h2><span class="sq">■</span> Grammar corrections</h2>
    <ul id="rGrammar"></ul>

    <h2><span class="sq">■</span> Vocabulary upgrades</h2>
    <ul id="rVocabulary"></ul>

    <h2><span class="sq">■</span> A more natural version</h2>
    <div class="better" id="rBetter"></div>

    <h2><span class="sq">■</span> Fluency</h2>
    <p id="rFluency"></p>

    <h2><span class="sq">■</span> Practice band estimate</h2>
    <p><span class="band" id="rBand"></span></p>
    <p id="rEncouragement"></p>
    <div class="row">
      <button id="downloadReport" type="button">⬇ Download feedback report (.txt)</button>
    </div>
  </section>

  <section class="card">
    <h2 class="card-title"><span class="sq">■</span> HOW IT WORKS</h2>
    <div class="steps">
      <div class="step">
        <div class="step-num">1</div>
        <h3>Pick a question</h3>
        <p>Choose Part 1, 2, or 3 and get a real IELTS speaking question. Tap "New question" any time.</p>
      </div>
      <div class="step">
        <div class="step-num">2</div>
        <h3>Record your answer</h3>
        <p>Speak into your microphone for up to 2 minutes, listen back, and re-record until you are happy.</p>
      </div>
      <div class="step">
        <div class="step-num">3</div>
        <h3>Get AI feedback</h3>
        <p>Your speech is transcribed and reviewed for pronunciation, grammar, vocabulary, and fluency.</p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2 class="card-title"><span class="sq">■</span> WHAT YOU GET</h2>
    <div class="features">
      <div class="feature">
        <span class="tag">Transcript</span>
        <h3>See what you said</h3>
        <p>A full transcript of your answer, so you can spot repeated words and unfinished sentences.</p>
      </div>
      <div class="feature">
        <span class="tag">Pronunciation</span>
        <h3>Sound clearer</h3>
        <p>Concrete tips on sounds that are easy to miss, like /θ/, /v/ vs /w/, and final consonants.</p>
      </div>
      <div class="feature">
        <span class="tag">Grammar</span>
        <h3>Fix key mistakes</h3>
        <p>Your most important grammar errors, corrected one by one with a short explanation of each.</p>
      </div>
      <div class="feature">
        <span class="tag">Vocabulary</span>
        <h3>Say it better</h3>
        <p>More natural, higher-level word choices to replace basic or repeated expressions.</p>
      </div>
      <div class="feature">
        <span class="tag">Rewrite</span>
        <h3>A Band 7 version</h3>
        <p>Your own ideas rewritten the way a fluent speaker would say them — great for shadowing practice.</p>
      </div>
      <div class="feature">
        <span class="tag">Band estimate</span>
        <h3>Know where you stand</h3>
        <p>An honest practice estimate with fluency comments, so you can track progress over time.</p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2 class="card-title"><span class="sq">■</span> QUICK TIPS</h2>
    <div class="tips">
      <div class="tip">
        <h3>Part 1 · Everyday</h3>
        <p>Part 1 lasts 4–5 minutes in the real test. Answer each question in about 20–40 seconds: give your answer, then one reason or example. Don't stop at one sentence.</p>
      </div>
      <div class="tip">
        <h3>Part 2 · Cue card</h3>
        <p>Official format: 1 minute to prepare, then speak for 1–2 minutes covering every bullet point. The examiner stops you at 2 minutes.</p>
      </div>
      <div class="tip">
        <h3>Part 3 · Discussion</h3>
        <p>Part 3 lasts 4–5 minutes in the real test. Give an opinion, a reason, and an example, about 40–60 seconds per answer. Examiners reward developed ideas, not long pauses.</p> not long pauses.</p>
      </div>
    </div>
  </section>

  <section class="card">
    <h2 class="card-title"><span class="sq">■</span> FAQ</h2>
    <details class="faq">
      <summary>Is the band estimate my official IELTS score?</summary>
      <p>No. It is a practice estimate based on one short answer, meant to show you what to improve next. Your real score depends on the full test with a human examiner.</p>
    </details>
    <details class="faq">
      <summary>How long should I speak?</summary>
      <p>The full IELTS Speaking test lasts 11–14 minutes. Part 1: 4–5 minutes of short questions, about 20–40 seconds per answer. Part 2: 1 minute to prepare, then speak for 1–2 minutes; the examiner stops you at 2 minutes. Part 3: 4–5 minutes of discussion, about 40–60 seconds per answer. This app follows the same timings.</p>
    </details>
    <details class="faq">
      <summary>Is my recording stored?</summary>
      <p>No. Your audio is sent to the AI provider for transcription and feedback, held only in a temporary file during analysis, and deleted right after. This app does not store your recordings. Your practice history (question, date, and band estimate) is kept only in your own browser.</p>
    </details>
    <details class="faq">
      <summary>Who can use this coach?</summary>
      <p>Anyone preparing for IELTS Speaking, wherever you are from. Pick a part, record an answer, and get feedback you can act on right away.</p>
    </details>
  </section>

  <section class="card" id="historyCard" hidden>
    <h2 class="card-title"><span class="sq">■</span> PRACTICE HISTORY</h2>
    <div id="history"></div>
  </section>

  <footer>Feedback is generated by AI. The band estimate is for practice only and is not an official IELTS score.</footer>
</div>

<script>
const QUESTIONS = {{ questions | tojson }};
const PART_HINTS = {
  1: "Part 1 (4–5 minutes in the real test): everyday topics — answer each question for about 20–40 seconds and explain your reasons.",
  2: "Part 2 (official format): 1 minute to prepare with notes, then speak for 1–2 minutes. The examiner stops you at 2 minutes, so aim to fill the time.",
  3: "Part 3 (4–5 minutes in the real test): abstract discussion — give an opinion, a reason, and an example; speak for about 40–60 seconds per answer."
};
const MAX_SECONDS = 120;
const MIN_SECONDS = 10;

let currentPart = 1;
let currentQuestion = null;
let audioBlob = null;      // recorded or uploaded audio
let audioName = "recording.webm";
let mediaRecorder = null;
let chunks = [];
let timerId = null;
let seconds = 0;
let audioUrl = null;
let suppressNextAudio = false;
const partState = {};  // each part keeps its own question, recording and feedback

const $ = (id) => document.getElementById(id);

function pickQuestion() {
  const pool = QUESTIONS.filter(q => q.part === currentPart);
  let next = pool[Math.floor(Math.random() * pool.length)];
  if (pool.length > 1) {
    while (currentQuestion && next.question === currentQuestion.question) {
      next = pool[Math.floor(Math.random() * pool.length)];
    }
  }
  currentQuestion = next;
  $("topic").textContent = "Topic: " + next.topic;
  $("question").textContent = next.question;
    $("partHint").textContent = PART_HINTS[currentPart];
  $("prepBox").hidden = currentPart !== 2;
  resetPrep();
  if (currentPart === 2) $("prepNotes").value = "";
  delete partState[currentPart];
  clearRecording();
}

function savePartState() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    suppressNextAudio = true;
    mediaRecorder.stop();
  }
  clearInterval(timerId);
  partState[currentPart] = {
    question: currentQuestion,
    audioBlob, audioName, audioUrl, seconds,
    submitDisabled: $("submitBtn").disabled,
    error: $("error").textContent,
    resultHidden: $("result").hidden,
    resultHtml: $("result").innerHTML,
    prepNotes: $("prepNotes").value
  };
}

function restorePartState() {
  const s = partState[currentPart];
  if (!s || !s.question) { pickQuestion(); return; }
  currentQuestion = s.question;
  audioBlob = s.audioBlob;
  audioName = s.audioName;
  audioUrl = s.audioUrl;
  seconds = s.seconds;
  $("topic").textContent = "Topic: " + s.question.topic;
  $("question").textContent = s.question.question;
  $("partHint").textContent = PART_HINTS[currentPart];
  $("prepBox").hidden = currentPart !== 2;
  resetPrep();
  $("prepNotes").value = s.prepNotes || "";
  const player = $("playback");
  if (audioUrl) {
    player.src = audioUrl;
    player.hidden = false;
    const link = $("downloadLink");
    link.href = audioUrl;
    link.download = "ielts-part" + currentPart + "-" + audioName;
    $("downloadRow").hidden = false;
    $("recordBtn").textContent = "● Record again";
  } else {
    player.pause();
    player.removeAttribute("src");
    player.hidden = true;
    $("downloadRow").hidden = true;
    $("recordBtn").textContent = "● Start recording";
  }
  $("timer").textContent = fmt(seconds);
  $("recState").innerHTML = "";
  $("submitBtn").disabled = s.submitDisabled;
  $("error").textContent = s.error;
  $("fileInput").value = "";
  $("result").innerHTML = s.resultHtml;
  $("result").hidden = s.resultHidden;
}

function clearRecording() {
  // Switching part or question starts fresh: stop any recording in
  // progress and remove the previous answer's playback and feedback.
  if (mediaRecorder && mediaRecorder.state === "recording") {
    suppressNextAudio = true;
    mediaRecorder.stop();
  }
  clearInterval(timerId);
  seconds = 0;
  audioBlob = null;
  if (audioUrl) { URL.revokeObjectURL(audioUrl); audioUrl = null; }
  const player = $("playback");
  player.pause();
  player.removeAttribute("src");
  player.hidden = true;
  $("downloadRow").hidden = true;
  $("timer").textContent = "00:00";
  $("recState").innerHTML = "";
  $("recordBtn").textContent = "● Start recording";
  $("submitBtn").disabled = true;
  $("error").textContent = "";
  $("fileInput").value = "";
  $("result").hidden = true;
}

let prepId = null;
function resetPrep() {
  if (prepId) { clearInterval(prepId); prepId = null; }
  $("prepTimer").textContent = "01:00";
  $("prepBtn").disabled = false;
  $("prepBtn").textContent = "▶ Start 1-minute prep";
}
$("prepBtn").addEventListener("click", () => {
  let left = 60;
  $("prepBtn").disabled = true;
  $("prepBtn").textContent = "Preparing…";
  $("prepTimer").textContent = "01:00";
  prepId = setInterval(() => {
    left -= 1;
    $("prepTimer").textContent = fmt(Math.max(left, 0));
    if (left <= 0) {
      clearInterval(prepId);
      prepId = null;
      $("prepBtn").disabled = false;
      $("prepBtn").textContent = "Prep time up — start recording!";
    }
  }, 1000);
});

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    const nextPart = parseInt(tab.dataset.part, 10);
    if (nextPart === currentPart) return;
    savePartState();
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    currentPart = nextPart;
    restorePartState();
  });
});
$("newQuestion").addEventListener("click", pickQuestion);

function fmt(s) {
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}

function setAudio(blob, name, durationSeconds = null) {
  if (suppressNextAudio) { suppressNextAudio = false; return; }
  audioBlob = blob;
  audioName = name;
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = URL.createObjectURL(blob);
  const player = $("playback");
  player.src = audioUrl;
  player.hidden = false;
  const link = $("downloadLink");
  link.href = audioUrl;
  link.download = "ielts-part" + currentPart + "-" + name;
  $("downloadRow").hidden = false;
  if (durationSeconds !== null && durationSeconds < MIN_SECONDS) {
    // Too short for the AI to judge: guide the student instead of
    // sending it to the API and failing with a confusing error.
    $("submitBtn").disabled = true;
    $("error").textContent = "That recording was only " + durationSeconds +
      " seconds — too short to give feedback on. Please record again and speak in English for at least 30 seconds, close to the microphone.";
    return;
  }
  $("submitBtn").disabled = false;
  $("error").textContent = "";
}

async function toggleRecord() {
  if (mediaRecorder && mediaRecorder.state === "recording") {
    mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    chunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    mediaRecorder.onstop = () => {
      stream.getTracks().forEach(t => t.stop());
      clearInterval(timerId);
      $("recordBtn").textContent = "● Record again";
      $("recState").innerHTML = "";
      const type = mediaRecorder.mimeType || "audio/webm";
      const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
      setAudio(new Blob(chunks, { type }), "recording." + ext, seconds);
    };
    mediaRecorder.start();
    seconds = 0;
    $("timer").textContent = fmt(0);
    $("recordBtn").textContent = "■ Stop";
    $("recState").innerHTML = '<span class="recording-dot">●</span> Recording…';
    timerId = setInterval(() => {
      seconds += 1;
      $("timer").textContent = fmt(seconds);
      if (seconds >= MAX_SECONDS && mediaRecorder.state === "recording") mediaRecorder.stop();
    }, 1000);
  } catch (err) {
    $("error").textContent = "Couldn't access the microphone. Please allow microphone access in your browser, or upload an audio file below instead.";
  }
}
$("recordBtn").addEventListener("click", toggleRecord);

$("fileInput").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (file) setAudio(file, file.name);
});

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  }[c]));
}

function renderResult(data) {
  $("rTranscript").textContent = data.transcript || "";
  $("rPronunciation").innerHTML =
    (data.pronunciation_tips || []).map(t => "<li>" + esc(t) + "</li>").join("") ||
    "<li>No pronunciation issues spotted this time — keep it up.</li>";
  $("rGrammar").innerHTML =
    (data.grammar || []).map(g =>
      "<li><span class='strike'>" + esc(g.original) + "</span> → " +
      "<span class='fixed'>" + esc(g.corrected) + "</span>" +
      (g.explanation ? "<div class='explain'>" + esc(g.explanation) + "</div>" : "") +
      "</li>").join("") ||
    "<li>No obvious grammar mistakes found. Well done.</li>";
  $("rVocabulary").innerHTML =
    (data.vocabulary || []).map(v =>
      "<li>" + esc(v.original) + " → <span class='fixed'>" + esc(v.better) + "</span></li>"
    ).join("") || "<li>Your word choice already sounds natural.</li>";
  $("rBetter").textContent = data.better_version || "";
  $("rFluency").textContent = data.fluency || "";
  $("rBand").textContent = data.band_estimate || "";
  $("rEncouragement").textContent = data.encouragement || "";
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth" });
}

function saveHistory(data) {
  const key = "ielts-coach-history";
  let list = [];
  try { list = JSON.parse(localStorage.getItem(key) || "[]"); } catch (e) { list = []; }
  list.unshift({
    date: new Date().toLocaleString("en-GB"),
    question: currentQuestion ? currentQuestion.question : "",
    band: data.band_estimate || ""
  });
  localStorage.setItem(key, JSON.stringify(list.slice(0, 20)));
  renderHistory();
}

function renderHistory() {
  let list = [];
  try { list = JSON.parse(localStorage.getItem("ielts-coach-history") || "[]"); } catch (e) { list = []; }
  if (!list.length) { $("historyCard").hidden = true; return; }
  $("historyCard").hidden = false;
  $("history").innerHTML = list.map(item =>
    "<div class='history-item'><div>" + esc(item.question) + "</div>" +
    "<div class='history-meta'>" + esc(item.date) + " · practice band " + esc(item.band) + "</div></div>"
  ).join("");
}

$("submitBtn").addEventListener("click", async () => {
  if (!audioBlob) return;
  $("error").textContent = "";
  $("loading").hidden = false;
  $("submitBtn").disabled = true;
  const form = new FormData();
  form.append("audio", audioBlob, audioName);
  form.append("question", currentQuestion ? currentQuestion.question : "");
  form.append("language", $("langSelect").value);
  try {
    const resp = await fetch("/analyze", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Analysis failed. Please try again in a moment.");
    renderResult(data);
    saveHistory(data);
  } catch (err) {
    $("error").textContent = err.message || "Something went wrong with the network. Please try again in a moment.";
  } finally {
    $("loading").hidden = true;
    $("submitBtn").disabled = false;
  }
});

// Download a plain-text report containing only the AI feedback itself:
// no transcript, no question, no personal information.
document.addEventListener("click", (e) => {
  if (e.target.id !== "downloadReport") return;
  const lines = [
    "IELTS Speaking Coach — Feedback Report",
    "Generated by AI. The band estimate is an AI practice estimate only,",
    "not an official IELTS score.",
    "",
    "Practice band estimate (AI): " + $("rBand").textContent,
    "",
    "Pronunciation tips:",
    $("rPronunciation").innerText,
    "",
    "Grammar corrections:",
    $("rGrammar").innerText,
    "",
    "Vocabulary upgrades:",
    $("rVocabulary").innerText,
    "",
    "A more natural version:",
    $("rBetter").textContent,
    "",
    "Fluency:",
    $("rFluency").textContent,
    "",
    $("rEncouragement").textContent
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "ielts-feedback-report.txt";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

// ---- Feedback / below-content language (question stays in English) ----
const I18N = {
"Record an answer to a real IELTS question and get AI feedback on pronunciation, grammar, and vocabulary — in seconds, for IELTS candidates everywhere.": {zh:"录下你对真实雅思题目的回答，几秒内获得发音、语法和词汇的 AI 反馈——面向全世界的雅思考生。",ja:"本番形式の質問に答えて録音すると、発音・文法・語彙のAIフィードバックが数秒で得られます。世界中のIELTS受験者向け。",es:"Graba una respuesta a una pregunta real de IELTS y recibe comentarios de IA sobre pronunciación, gramática y vocabulario en segundos, para candidatos de todo el mundo.",de:"Nimm eine Antwort auf eine echte IELTS-Frage auf und erhalte in Sekunden KI-Feedback zu Aussprache, Grammatik und Wortschatz — für IELTS-Kandidaten überall.",ko:"실제 IELTS 질문에 답해 녹음하면 발음, 문법, 어휘에 대한 AI 피드백을 몇 초 만에 받을 수 있습니다. 전 세계 IELTS 수험생을 위해."},
"Feedback language": {zh:"反馈语言",ja:"フィードバック言語",es:"Idioma de los comentarios",de:"Feedback-Sprache",ko:"피드백 언어"},
"Please choose your feedback language before you start the test.": {zh:"请您务必在开始测试前选择您所需要的语言。",ja:"テストを始める前に、必ずご希望の言語を選んでください。",es:"Por favor, elige el idioma que necesitas antes de empezar la prueba.",de:"Bitte wähle unbedingt vor Beginn des Tests deine gewünschte Sprache.",ko:"테스트를 시작하기 전에 꼭 필요한 언어를 선택해 주세요."},
"★ Welcome to my GitHub — star this project": {zh:"★ 欢迎来到我的 GitHub — 给这个项目点星",ja:"★ 私のGitHubへようこそ — このプロジェクトにスターを",es:"★ Bienvenido a mi GitHub — dale una estrella a este proyecto",de:"★ Willkommen auf meinem GitHub — gib diesem Projekt einen Stern",ko:"★ 제 GitHub에 오신 것을 환영합니다 — 이 프로젝트에 스타를 눌러주세요"},
"HOW IT WORKS": {zh:"如何使用",ja:"使い方",es:"CÓMO FUNCIONA",de:"SO FUNKTIONIERT ES",ko:"사용 방법"},
"Pick a question": {zh:"选择题目",ja:"質問を選ぶ",es:"Elige una pregunta",de:"Frage auswählen",ko:"질문 선택"},
"Choose Part 1, 2, or 3 and get a real IELTS speaking question. Tap \"New question\" any time.": {zh:"选择 Part 1、2 或 3，获取一道真实雅思口语题。随时点“New question”换题。",ja:"Part 1・2・3 を選ぶと本番形式の質問が出ます。「New question」でいつでも変更できます。",es:"Elige la Parte 1, 2 o 3 y recibe una pregunta real de IELTS. Toca «New question» cuando quieras.",de:"Wähle Teil 1, 2 oder 3 und erhalte eine echte IELTS-Frage. Tippe jederzeit auf „New question“.",ko:"Part 1, 2, 3 중 하나를 선택하면 실제 IELTS 질문이 나옵니다. 언제든 “New question”을 눌러 바꿀 수 있습니다."},
"Record your answer": {zh:"录制回答",ja:"回答を録音",es:"Graba tu respuesta",de:"Antwort aufnehmen",ko:"답변 녹음"},
"Speak into your microphone for up to 2 minutes, listen back, and re-record until you are happy.": {zh:"对着麦克风说最长 2 分钟，可以回听，不满意就重录。",ja:"マイクに向かって最大2分話し、再生して、納得いくまで録り直せます。",es:"Habla al micrófono hasta 2 minutos, escúchate y vuelve a grabar hasta quedar satisfecho.",de:"Sprich bis zu 2 Minuten ins Mikrofon, höre es dir an und nimm neu auf, bis du zufrieden bist.",ko:"마이크에 최대 2분까지 말하고, 다시 들어보고, 만족할 때까지 재녹음할 수 있습니다."},
"Get AI feedback": {zh:"获取 AI 反馈",ja:"AIフィードバック",es:"Recibe comentarios de IA",de:"KI-Feedback erhalten",ko:"AI 피드백 받기"},
"Your speech is transcribed and reviewed for pronunciation, grammar, vocabulary, and fluency.": {zh:"你的语音会被转写，并从发音、语法、词汇和流利度方面点评。",ja:"音声が文字起こしされ、発音・文法・語彙・流暢さが評価されます。",es:"Tu voz se transcribe y se revisa en pronunciación, gramática, vocabulario y fluidez.",de:"Deine Sprache wird transkribiert und zu Aussprache, Grammatik, Wortschatz und Flüssigkeit bewertet.",ko:"음성이 텍스트로 변환되고 발음, 문법, 어휘, 유창성이 평가됩니다."},
"WHAT YOU GET": {zh:"你将获得",ja:"得られるもの",es:"QUÉ OBTIENES",de:"WAS DU BEKOMMST",ko:"제공 내용"},
"See what you said": {zh:"看清自己说了什么",ja:"自分の発話を確認",es:"Ve lo que dijiste",de:"Sieh, was du gesagt hast",ko:"내가 말한 내용 확인"},
"A full transcript of your answer, so you can spot repeated words and unfinished sentences.": {zh:"回答的完整转写，方便发现重复词和没说完的句子。",ja:"回答の全文が表示され、繰り返しや言いかけの文に気づけます。",es:"Transcripción completa de tu respuesta para detectar repeticiones y frases incompletas.",de:"Vollständiges Transkript deiner Antwort, um Wiederholungen und unfertige Sätze zu erkennen.",ko:"답변 전체 텍스트로 반복 단어와 미완성 문장을 확인할 수 있습니다."},
"Sound clearer": {zh:"发音更清晰",ja:"より明瞭な発音",es:"Suena más claro",de:"Klarer klingen",ko:"더 또렷한 발음"},
"Concrete tips on sounds that are easy to miss, like /θ/, /v/ vs /w/, and final consonants.": {zh:"针对容易出错的发音给出具体建议，如 /θ/、/v/ 与 /w/、词尾辅音。",ja:"/θ/、/v/ と /w/、語末子音など、間違えやすい音への具体的な助言。",es:"Consejos concretos sobre sonidos fáciles de fallar, como /θ/, /v/ frente a /w/ y consonantes finales.",de:"Konkrete Tipps zu leicht verwechselbaren Lauten wie /θ/, /v/ vs. /w/ und Endkonsonanten.",ko:"/θ/, /v/와 /w/, 끝자음처럼 틀리기 쉬운 발음에 대한 구체적인 팁."},
"Fix key mistakes": {zh:"改正关键错误",ja:"重要な間違いを修正",es:"Corrige errores clave",de:"Wichtige Fehler beheben",ko:"핵심 실수 교정"},
"Your most important grammar errors, corrected one by one with a short explanation of each.": {zh:"最重要的语法错误逐个改正，并附简短讲解。",ja:"最も重要な文法ミスを一つずつ直し、短い説明を付けます。",es:"Tus errores gramaticales más importantes, corregidos uno a uno con una breve explicación.",de:"Deine wichtigsten Grammatikfehler, einzeln korrigiert mit kurzer Erklärung.",ko:"가장 중요한 문법 오류를 하나씩 고치고 짧게 설명합니다."},
"Say it better": {zh:"说得更地道",ja:"より自然な表現",es:"Dilo mejor",de:"Besser ausdrücken",ko:"더 자연스럽게 말하기"},
"More natural, higher-level word choices to replace basic or repeated expressions.": {zh:"用更自然、更高级的词汇替换基础或重复的表达。",ja:"基本的・繰り返しの表現を、より自然で高度な語彙に置き換えます。",es:"Palabras más naturales y de nivel alto para sustituir expresiones básicas o repetidas.",de:"Natürlichere, anspruchsvollere Wortwahl statt einfacher oder wiederholter Ausdrücke.",ko:"기본적이거나 반복되는 표현을 더 자연스럽고 수준 높은 어휘로 바꿉니다."},
"A Band 7 version": {zh:"7 分版本",ja:"Band 7 バージョン",es:"Una versión Band 7",de:"Eine Band-7-Version",ko:"Band 7 버전"},
"Your own ideas rewritten the way a fluent speaker would say them — great for shadowing practice.": {zh:"把你的想法改写成流利说话者的说法，适合跟读练习。",ja:"自分の考えを流暢な話者の言い方に書き換え。シャドーイングに最適。",es:"Tus ideas reescritas como las diría un hablante fluido, ideal para shadowing.",de:"Deine Ideen so umformuliert, wie ein fließender Sprecher sie sagen würde — ideal zum Shadowing.",ko:"내 생각을 유창한 화자처럼 다시 써 주어 섀도잉 연습에 좋습니다."},
"Know where you stand": {zh:"了解自己的水平",ja:"現在地を知る",es:"Conoce tu nivel",de:"Wisse, wo du stehst",ko:"현재 수준 파악"},
"An honest practice estimate with fluency comments, so you can track progress over time.": {zh:"诚实的练习分数估计加流利度点评，方便跟踪进步。",ja:"正直な練習スコア推定と流暢さコメントで、進歩を追跡できます。",es:"Una estimación honesta de práctica con comentarios de fluidez para seguir tu progreso.",de:"Eine ehrliche Übungseinschätzung mit Flüssigkeitskommentaren, um Fortschritte zu verfolgen.",ko:"솔직한 연습 점수 추정과 유창성 코멘트로 발전을 추적할 수 있습니다."},
"QUICK TIPS": {zh:"快速提示",ja:"クイックヒント",es:"CONSEJOS RÁPIDOS",de:"KURZTIPPS",ko:"빠른 팁"},
"Part 1 lasts 4–5 minutes in the real test. Answer each question in about 20–40 seconds: give your answer, then one reason or example. Don't stop at one sentence.": {zh:"正式考试 Part 1 共 4–5 分钟。每题答约 20–40 秒：先回答，再给一个理由或例子，不要只说一句。",ja:"本番の Part 1 は4〜5分。各質問に約20〜40秒、答え＋理由か例を。1文で止めないこと。",es:"La Parte 1 dura 4–5 minutos en el examen real. Responde cada pregunta en 20–40 segundos: respuesta y una razón o ejemplo.",de:"Teil 1 dauert in der echten Prüfung 4–5 Minuten. Antworte je Frage ca. 20–40 Sekunden: Antwort plus Grund oder Beispiel.",ko:"실제 시험 Part 1은 4–5분입니다. 각 질문에 약 20–40초로 답하고 이유나 예를 덧붙이세요."},
"Official format: 1 minute to prepare, then speak for 1–2 minutes covering every bullet point. The examiner stops you at 2 minutes.": {zh:"官方形式：准备 1 分钟，然后说 1–2 分钟并覆盖每个要点，考官在 2 分钟叫停。",ja:"公式形式：準備1分、その後1〜2分話し、全項目に触れる。2分で止められます。",es:"Formato oficial: 1 minuto de preparación y luego habla 1–2 minutos cubriendo cada punto. Te detienen a los 2 minutos.",de:"Offizielles Format: 1 Minute Vorbereitung, dann 1–2 Minuten sprechen und alle Punkte abdecken. Stopp nach 2 Minuten.",ko:"공식 형식: 1분 준비 후 1–2분 말하며 모든 항목을 다루세요. 2분에 중단됩니다."},
"Part 3 lasts 4–5 minutes in the real test. Give an opinion, a reason, and an example, about 40–60 seconds per answer. Examiners reward developed ideas, not long pauses.": {zh:"正式考试 Part 3 共 4–5 分钟。给出观点、理由和例子，每题约 40–60 秒。考官看重展开的想法，不是长停顿。",ja:"本番の Part 3 は4〜5分。意見・理由・例を約40〜60秒で。長い沈黙より展開した考えが評価されます。",es:"La Parte 3 dura 4–5 minutos. Da opinión, razón y ejemplo, unos 40–60 segundos por respuesta.",de:"Teil 3 dauert 4–5 Minuten. Meinung, Grund und Beispiel, ca. 40–60 Sekunden je Antwort.",ko:"실제 시험 Part 3은 4–5분입니다. 의견, 이유, 예를 약 40–60초로 말하세요."},
"Is the band estimate my official IELTS score?": {zh:"这个分数估计是我的官方雅思成绩吗？",ja:"このスコア推定は公式スコアですか？",es:"¿La estimación es mi nota oficial de IELTS?",de:"Ist die Bandeinschätzung meine offizielle IELTS-Note?",ko:"이 점수 추정이 공식 IELTS 점수인가요?"},
"No. It is a practice estimate based on one short answer, meant to show you what to improve next. Your real score depends on the full test with a human examiner.": {zh:"不是。它是基于一次短回答的练习估计，用来指出下一步改进方向。真实成绩取决于与真人考官的完整考试。",ja:"いいえ。短い回答1つに基づく練習推定で、次に改善すべき点を示すものです。実際のスコアは人間試験官との全試験で決まります。",es:"No. Es una estimación de práctica basada en una respuesta corta. Tu nota real depende del examen completo con un examinador humano.",de:"Nein. Es ist eine Übungseinschätzung aus einer kurzen Antwort. Deine echte Note hängt von der vollständigen Prüfung mit Prüfer ab.",ko:"아니요. 짧은 답변 하나를 바탕으로 한 연습 추정입니다. 실제 점수는 인간 시험관과의 전체 시험으로 결정됩니다."},
"How long should I speak?": {zh:"我应该说多久？",ja:"どれくらい話すべきですか？",es:"¿Cuánto debo hablar?",de:"Wie lange sollte ich sprechen?",ko:"얼마나 말해야 하나요?"},
"The full IELTS Speaking test lasts 11–14 minutes. Part 1: 4–5 minutes of short questions, about 20–40 seconds per answer. Part 2: 1 minute to prepare, then speak for 1–2 minutes; the examiner stops you at 2 minutes. Part 3: 4–5 minutes of discussion, about 40–60 seconds per answer. This app follows the same timings.": {zh:"雅思口语全程 11–14 分钟。Part 1：4–5 分钟短问题，每题约 20–40 秒。Part 2：准备 1 分钟，说 1–2 分钟，2 分钟叫停。Part 3：4–5 分钟讨论，每题约 40–60 秒。本应用遵循相同时间。",ja:"IELTSスピーキング全体は11〜14分。Part 1：4〜5分、各約20〜40秒。Part 2：準備1分、1〜2分話す。Part 3：4〜5分、各約40〜60秒。本アプリも同じ時間です。",es:"El examen completo dura 11–14 minutos. Parte 1: 4–5 minutos, 20–40 segundos por respuesta. Parte 2: 1 minuto de preparación y 1–2 hablando. Parte 3: 4–5 minutos, 40–60 segundos por respuesta. Esta app sigue los mismos tiempos.",de:"Die ganze IELTS-Speaking-Prüfung dauert 11–14 Minuten. Teil 1: 4–5 Minuten, ca. 20–40 Sekunden je Antwort. Teil 2: 1 Minute Vorbereitung, 1–2 Minuten sprechen. Teil 3: 4–5 Minuten, ca. 40–60 Sekunden je Antwort. Diese App folgt denselben Zeiten.",ko:"IELTS 스피킹 전체는 11–14분입니다. Part 1: 4–5분, 답변당 약 20–40초. Part 2: 1분 준비, 1–2분 말하기. Part 3: 4–5분, 답변당 약 40–60초. 이 앱도 같은 시간을 따릅니다."},
"Is my recording stored?": {zh:"我的录音会被保存吗？",ja:"録音は保存されますか？",es:"¿Se guarda mi grabación?",de:"Wird meine Aufnahme gespeichert?",ko:"녹음이 저장되나요?"},
"No. Your audio is sent to the AI provider for transcription and feedback, held only in a temporary file during analysis, and deleted right after. This app does not store your recordings. Your practice history (question, date, and band estimate) is kept only in your own browser.": {zh:"不会。音频发送给 AI 服务商转写和反馈，分析时只存临时文件，之后立即删除。本应用不保存录音。练习历史只存在你自己的浏览器里。",ja:"いいえ。音声はAI事業者に送られ、分析中のみ一時ファイルに置かれ、直後に削除されます。録音は保存されません。履歴はブラウザ内のみです。",es:"No. Tu audio se envía al proveedor de IA, se guarda solo en un archivo temporal durante el análisis y se borra después. El historial queda solo en tu navegador.",de:"Nein. Dein Audio geht an den KI-Anbieter, liegt nur während der Analyse in einer temporären Datei und wird danach gelöscht. Verlauf bleibt nur in deinem Browser.",ko:"아니요. 오디오는 AI 제공업체로 전송되어 분석 중에만 임시 파일에 보관되고 바로 삭제됩니다. 기록은 브라우저에만 남습니다."},
"Who can use this coach?": {zh:"谁可以使用这个陪练？",ja:"誰が使えますか？",es:"¿Quién puede usar este coach?",de:"Wer kann diesen Coach nutzen?",ko:"누가 사용할 수 있나요?"},
"Anyone preparing for IELTS Speaking, wherever you are from. Pick a part, record an answer, and get feedback you can act on right away.": {zh:"任何准备雅思口语的人，无论你来自哪里。选一个 Part，录下回答，立刻得到可执行的反馈。",ja:"出身を問わず、IELTSスピーキングを準備する誰でも。パートを選び、録音し、すぐ使えるフィードバックを得られます。",es:"Cualquiera que se prepare para IELTS Speaking, sea de donde sea. Elige una parte, graba y recibe comentarios accionables.",de:"Jeder, der sich auf IELTS Speaking vorbereitet, egal woher. Teil wählen, aufnehmen, sofort umsetzbares Feedback erhalten.",ko:"어디 출신이든 IELTS 스피킹을 준비하는 누구나 사용할 수 있습니다. 파트를 고르고 녹음하면 바로 활용할 피드백을 받습니다."},
"PRACTICE HISTORY": {zh:"练习历史",ja:"練習履歴",es:"HISTORIAL DE PRÁCTICA",de:"ÜBUNGSVERLAUF",ko:"연습 기록"},
"Feedback is generated by AI. The band estimate is for practice only and is not an official IELTS score.": {zh:"反馈由 AI 生成。分数估计仅供练习，不是官方雅思成绩。",ja:"フィードバックはAI生成です。スコア推定は練習用で、公式IELTSスコアではありません。",es:"Los comentarios los genera IA. La estimación es solo de práctica, no una nota oficial de IELTS.",de:"Feedback wird von KI erzeugt. Die Bandeinschätzung ist nur Übung, keine offizielle IELTS-Note.",ko:"피드백은 AI가 생성합니다. 점수 추정은 연습용이며 공식 IELTS 점수가 아닙니다."}
};
const TITLES = {
  en: 'IELTS<br><span class="hl">SPEAKING</span> COACH',
  zh: 'IELTS<br><span class="hl">口语</span>陪练',
  ja: 'IELTS<br><span class="hl">スピーキング</span>コーチ',
  es: 'IELTS<br><span class="hl">SPEAKING</span> COACH',
  de: 'IELTS<br><span class="hl">SPEAKING</span> COACH',
  ko: 'IELTS<br><span class="hl">스피킹</span> 코치'
};
function applyLanguage(lang) {
  document.querySelector("header h1").innerHTML = TITLES[lang] || TITLES.en;
  document.querySelectorAll("header p, header label strong, header a.download-link, section.card h2, section.card h3, section.card p, section.card summary, footer").forEach(el => {
    if (el.closest("#result")) return;
    if (el.querySelector("a, select")) return;
    if (!el.dataset.en) el.dataset.en = el.textContent.trim();
    const key = el.dataset.en.replace(/^■\s*/, "");
    const entry = I18N[key];
    if (!entry) return;
    const text = lang === "en" ? key : (entry[lang] || key);
    const sq = el.querySelector(".sq");
    if (sq) { el.innerHTML = ""; el.appendChild(sq); el.appendChild(document.createTextNode(" " + text)); }
    else el.textContent = text;
  });
}
$("langSelect").value = localStorage.getItem("ielts-coach-lang") || "en";
applyLanguage($("langSelect").value);
$("langSelect").addEventListener("change", () => {
  localStorage.setItem("ielts-coach-lang", $("langSelect").value);
  applyLanguage($("langSelect").value);
  if (typeof applyTheme === "function") applyTheme();
});
// ---- Theme color presets (readable, classic palettes only) ----
const THEMES = [
  { name: "Blue", accent: "#2563eb", dark: "#1d4ed8", soft: "#dbe7ff", bg: "#eef1fb" },
  { name: "Christmas Red", accent: "#c81e1e", dark: "#991b1b", soft: "#fde3e3", bg: "#fdf0ef" },
  { name: "Forest Green", accent: "#15803d", dark: "#166534", soft: "#dcf5e5", bg: "#edf7f0" },
  { name: "Warm Amber", accent: "#b45309", dark: "#92400e", soft: "#fdeeda", bg: "#fdf6ec" },
  { name: "Royal Purple", accent: "#7c3aed", dark: "#6d28d9", soft: "#e9e2ff", bg: "#f3f0fd" }
];
const THEME_LABELS = {
  en: ["Theme", "Blue", "Christmas Red", "Forest Green", "Warm Amber", "Royal Purple"],
  zh: ["主题", "蓝色", "圣诞红", "森林绿", "暖琥珀", "皇家紫"],
  ja: ["テーマ", "ブルー", "クリスマスレッド", "フォレストグリーン", "ウォームアンバー", "ロイヤルパープル"],
  es: ["Tema", "Azul", "Rojo navideño", "Verde bosque", "Ámbar cálido", "Púrpura real"],
  de: ["Thema", "Blau", "Weihnachtsrot", "Waldgrün", "Warmes Bernstein", "Königslila"],
  ko: ["테마", "파랑", "크리스마스 레드", "포레스트 그린", "웜 앰버", "로열 퍼플"]
};
let themeIndex = Math.min(THEMES.length - 1, Math.max(0, parseInt(localStorage.getItem("ielts-coach-theme") || "0", 10) || 0));
function applyTheme() {
  const t = THEMES[themeIndex];
  const root = document.documentElement.style;
  root.setProperty("--accent", t.accent);
  root.setProperty("--accent-dark", t.dark);
  root.setProperty("--accent-soft", t.soft);
  root.setProperty("--bg", t.bg);
  const labels = THEME_LABELS[$("langSelect").value] || THEME_LABELS.en;
  $("themeBtn").textContent = "🎨 " + labels[0] + ": " + labels[themeIndex + 1];
  localStorage.setItem("ielts-coach-theme", String(themeIndex));
}
$("themeBtn").addEventListener("click", () => {
  themeIndex = (themeIndex + 1) % THEMES.length;
  applyTheme();
});
applyTheme();

// ---- Easter egg: click the logo badge 5 times ----
const EGG_TEXT = {
  en: ["OH HO HO HO!", "You found the laughing frog. Now back to speaking practice!", "Close"],
  zh: ["哦齁齁齁！", "你发现了大笑奶蛙。现在回去练口语吧！", "关闭"],
  ja: ["オホホホ！", "笑うカエルを見つけました。さあ、スピーキング練習に戻りましょう！", "閉じる"],
  es: ["¡OH HO HO HO!", "Encontraste la rana que se ríe. ¡Ahora vuelve a practicar speaking!", "Cerrar"],
  de: ["OH HO HO HO!", "Du hast den lachenden Frosch gefunden. Jetzt zurück zum Sprechtraining!", "Schließen"],
  ko: ["오호호호!", "웃는 개구리를 찾았어요. 이제 스피킹 연습으로 돌아가세요!", "닫기"]
};
function applyEggText() {
  const t = EGG_TEXT[$("langSelect").value] || EGG_TEXT.en;
  $("eggTitle").textContent = t[0];
  $("eggBody").textContent = t[1];
  $("eggClose").textContent = t[2];
}
let eggClicks = 0;
document.querySelector(".logo-badge").addEventListener("click", () => {
  eggClicks += 1;
  if (eggClicks >= 5) {
    eggClicks = 0;
    applyEggText();
    $("eggOverlay").classList.add("show");
  }
});
$("eggClose").addEventListener("click", () => $("eggOverlay").classList.remove("show"));
$("eggOverlay").addEventListener("click", (e) => {
  if (e.target.id === "eggOverlay") $("eggOverlay").classList.remove("show");
});

pickQuestion();
renderHistory();

// ---- Pixel mouse effects: trail hugs the cursor tip + click burst ----
(function () {
  const finePointer = window.matchMedia("(pointer: fine)").matches;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!finePointer || reducedMotion) return;

  const canvas = $("fxCanvas");
  const ctx = canvas.getContext("2d");
  const COLORS = ["#2563eb", "#5b8cff", "#f5b301", "#17203a"];
  let particles = [];
  let rafId = null;
  let lastX = null;
  let lastY = null;

  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener("resize", resize);

  function spawn(x, y, burst) {
    const n = burst ? 10 : 1;
    for (let i = 0; i < n; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = burst ? 0.6 + Math.random() * 1.8 : 0;
      particles.push({
        // Cursor-tip coordinates plus a small right/down offset so the
        // squares sit under the arrow body instead of looking left of it.
        x: x + 8, y: y + 4,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - (burst ? 0.6 : 0),
        size: burst ? 4 + Math.random() * 4 : 6,
        life: 1,
        decay: burst ? 0.015 + Math.random() * 0.01 : 0.025,
        burst: !!burst,
        color: COLORS[Math.floor(Math.random() * COLORS.length)]
      });
    }
    if (particles.length > 140) particles.splice(0, particles.length - 140);
    if (!rafId) rafId = requestAnimationFrame(tick);
  }

  function tick() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    particles = particles.filter(p => p.life > 0);
    for (const p of particles) {
      p.x += p.vx;
      p.y += p.vy;
      if (p.burst) p.vy += 0.045;
      p.life -= p.decay;
      const s = Math.max(1, Math.round(p.size * p.life));
      ctx.globalAlpha = Math.max(0, p.life) * 0.75;
      ctx.fillStyle = p.color;
      // Center each pixel square on the cursor tip point itself.
      ctx.fillRect(Math.round(p.x - s / 2), Math.round(p.y - s / 2), s, s);
    }
    ctx.globalAlpha = 1;
    rafId = particles.length ? requestAnimationFrame(tick) : null;
    if (!particles.length) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  window.addEventListener("pointermove", (e) => {
    // Use coalesced events so fast moves still trace the exact path of
    // the cursor tip, interpolating every few pixels with no throttle.
    const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [e];
    for (const ev of events) {
      const x = ev.clientX;
      const y = ev.clientY;
      if (lastX === null) {
        spawn(x, y, false);
      } else {
        const dx = x - lastX;
        const dy = y - lastY;
        const steps = Math.max(1, Math.floor(Math.hypot(dx, dy) / 14));
        for (let i = 1; i <= steps; i++) {
          spawn(lastX + (dx * i) / steps, lastY + (dy * i) / steps, false);
        }
      }
      lastX = x;
      lastY = y;
    }
  }, { passive: true });

  window.addEventListener("mousedown", (e) => {
    spawn(e.clientX, e.clientY, true);
  }, { passive: true });
})();
</script>
</body>
</html>

"""


@app.route("/")
def index():
    demo_mode = not get_ai_config()["api_key"]
    return render_template_string(INDEX_HTML, questions=QUESTIONS, demo_mode=demo_mode)


@app.route("/analyze", methods=["POST"])
def analyze():
    if "audio" not in request.files or request.files["audio"].filename == "":
        return jsonify({"error": "No audio received. Please record an answer or choose an audio file first."}), 400

    audio_file = request.files["audio"]
    question = request.form.get("question", "").strip()

    config = get_ai_config()
    client = get_ai_client(config)
    if client is None:
        # Demo mode: skip the API and return sample feedback for UI testing
        result = dict(DEMO_FEEDBACK)
        result["demo"] = True
        result["question"] = question
        return jsonify(result)

    # Save to a temp file (the transcription API needs a file object;
    # keeping the extension helps it detect the format)
    suffix = os.path.splitext(secure_filename(audio_file.filename))[1] or ".webm"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        with open(tmp_path, "rb") as fh:
            transcription = client.audio.transcriptions.create(
                model=config["asr_model"],
                file=fh,
                language="en",
            )
        transcript = (transcription.text or "").strip()
        if not transcript:
            return jsonify({"error": "We couldn't hear any English in that recording. Please move closer to the microphone, speak in English for at least 30 seconds, and try again."}), 422

        completion = client.chat.completions.create(
            model=config["chat_model"],
            response_format={"type": "json_object"},
            temperature=0.4,
            messages=[
                {
                    "role": "system",
                    "content": feedback_prompt(
                        request.form.get("language", "en").strip()
                    ),
                },
                {
                    "role": "user",
                    "content": f"IELTS question: {question}\n\nStudent's answer transcript:\n{transcript}",
                },
            ],
        )
        feedback = json.loads(completion.choices[0].message.content)
    except Exception as exc:  # API errors, network issues, etc. -> friendly message
        app.logger.exception("analyze failed")
        return jsonify({"error": f"Analysis failed. Please try again in a moment. ({type(exc).__name__})"}), 502
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    feedback["transcript"] = transcript
    feedback["question"] = question
    feedback["demo"] = False
    return jsonify(feedback)


@app.errorhandler(413)
def too_large(_err):
    return jsonify({"error": "That audio file is too large. Please keep it under 25MB (recordings under 2 minutes)."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
