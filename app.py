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

FEEDBACK_SYSTEM_PROMPT = """You are an experienced IELTS Speaking examiner giving practice feedback to a Chinese student.
You will receive the IELTS question and a transcript of the student's spoken answer (from speech recognition, so minor transcription errors are possible — do not blame the student for obvious ASR mistakes).

Respond ONLY with a JSON object with exactly these fields:
- "pronunciation_tips": list of strings in English. Based on words in the transcript that Chinese speakers commonly mispronounce (e.g. /θ/, /v/ vs /w/, final consonants, -ed endings, word stress), give concrete tips. 3-5 items.
- "grammar": list of objects {"original": "...", "corrected": "...", "explanation": "explanation in English"}. Pick the most important grammar mistakes (max 5). If none, empty list.
- "vocabulary": list of objects {"original": "...", "better": "..."}. Suggest more natural or higher-level word choices (max 4).
- "better_version": a natural, fluent rewrite of the student's answer at Band 7 level, keeping their ideas and roughly the same length.
- "fluency": one short paragraph in English about fluency and coherence.
- "band_estimate": a string like "6.0–6.5 (practice estimate, not an official score)". Be honest but encouraging; a short answer cannot score high.
- "encouragement": one or two sentences in English, specific and warm.

Write all explanations in English. Keep examples in English."""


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
