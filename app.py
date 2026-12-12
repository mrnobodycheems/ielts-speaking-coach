#!/usr/bin/env python3
"""雅思口语陪练 · IELTS Speaking Coach

Merry Shipmas hackathon MVP.
录音/上传音频 -> 语音转文字（ASR）-> 大模型给口语反馈（发音提示、语法、词汇、
更地道的说法、流利度、练习参考分）。

支持任何 OpenAI 兼容的 API 服务商（OpenAI、Nebius Token Factory、Groq、
SiliconFlow 等），通过环境变量配置：
- AI_API_KEY：API key（不填则回退读 OPENAI_API_KEY）
- AI_BASE_URL：接口地址，不填 = OpenAI 官方默认地址
- AI_CHAT_MODEL：反馈用的对话模型，默认 gpt-4o-mini
- AI_ASR_MODEL：转写用的语音模型，默认 whisper-1

API key 只从环境变量读取，永远不要把 key 写进代码或提交到 git。
没有 key 时自动进入演示模式，返回示例反馈，方便先测界面。
"""

import json
import os
import tempfile

from flask import Flask, jsonify, render_template_string, request
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 上传上限 25MB

# ---------------------------------------------------------------- 题库
# part: 1/2/3, topic: 话题（中文）, question: 英文题目
QUESTIONS = [
    # ---- Part 1：日常话题，短答
    {"part": 1, "topic": "学习", "question": "What are you studying in computer science right now, and why did you choose it?"},
    {"part": 1, "topic": "学习习惯", "question": "Do you prefer studying alone or with friends, and why?"},
    {"part": 1, "topic": "家乡", "question": "Where is your hometown, and what is it famous for?"},
    {"part": 1, "topic": "爱好", "question": "What do you usually do in your free time?"},
    {"part": 1, "topic": "科技", "question": "How often do you use your phone every day, and what do you use it for?"},
    {"part": 1, "topic": "食物", "question": "What kind of food do you like most, and why?"},
    # ---- Part 2：话题卡，讲 1–2 分钟
    {"part": 2, "topic": "人物", "question": "Describe a person who has influenced you a lot. You should say who this person is, how you know them, what they did, and explain why they influenced you."},
    {"part": 2, "topic": "地点", "question": "Describe a place you would like to visit in the future. You should say where it is, how you know about it, what you would do there, and explain why you want to visit it."},
    {"part": 2, "topic": "经历", "question": "Describe a time when you learned something new. You should say what you learned, when and where you learned it, how you learned it, and explain how you felt about it."},
    {"part": 2, "topic": "物品", "question": "Describe a piece of technology you use every day. You should say what it is, when you got it, how you use it, and explain why it is important to you."},
    {"part": 2, "topic": "目标", "question": "Describe a goal you want to achieve in the next few years. You should say what the goal is, why you set it, what you need to do, and explain how you will feel when you achieve it."},
    # ---- Part 3：抽象讨论
    {"part": 3, "topic": "教育", "question": "Do you think online learning will replace traditional classrooms in the future? Why or why not?"},
    {"part": 3, "topic": "科技与社会", "question": "How has artificial intelligence changed the way people work and study?"},
    {"part": 3, "topic": "城市生活", "question": "What are the advantages and disadvantages of living in a big city?"},
    {"part": 3, "topic": "环境", "question": "What can ordinary people do to protect the environment in their daily lives?"},
]

# ---------------------------------------------------------------- 演示模式示例
DEMO_FEEDBACK = {
    "transcript": (
        "I am study computer science, and right now I focus on programming and networks. "
        "I choose it because I like solve real problems with code, and I want understand how "
        "computers and the internet actually work. In future, I hope build useful software and "
        "keep improve my English so I can study and work with people from other countries."
    ),
    "pronunciation_tips": [
        "think /θ/：舌尖轻触上齿间再送气，不要读成 /s/ 或 /t/。",
        "very /v/：上齿轻咬下唇发音，和 /w/ 区分开（very ≠ wary）。",
        "词尾辅音别吞掉：worked、helped 的 -ed 要轻轻带出来。",
        "重音放在实词上：COMputer、proGRAMming、NETworks，句子才有节奏感。",
    ],
    "grammar": [
        {"original": "I am study computer science", "corrected": "I am studying computer science",
         "explanation": "be 动词后要用动词 -ing 形式表示正在进行。"},
        {"original": "I choose it because I like solve real problems", "corrected": "I chose it because I like solving real problems",
         "explanation": "选专业是过去的事，用过去时 chose；like 后面接动名词 solving。"},
        {"original": "I want understand how computers work", "corrected": "I want to understand how computers work",
         "explanation": "want 后面要加 to 再接动词原形。"},
        {"original": "In future, I hope build useful software", "corrected": "In the future, I hope to build useful software",
         "explanation": "in the future 是固定搭配；hope 后面也要加 to。"},
    ],
    "vocabulary": [
        {"original": "focus on programming", "better": "specialise in programming / concentrate on software development"},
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
    "fluency": "整体能听懂，句子之间有连接词（because、so），这是好习惯。主要问题是动词形式错误较多，会打断听者的理解；语速可以，停顿不多。先把时态和 to do 结构练稳，流利度会明显上去。",
    "band_estimate": "5.5–6.0（练习参考，非官方分数）",
    "encouragement": "内容很完整，逻辑也清楚，就是小语法错误拖了后腿。把上面 4 处改掉，再录一遍，你会听到明显的区别。",
}

FEEDBACK_SYSTEM_PROMPT = """You are an experienced IELTS Speaking examiner giving practice feedback to a Chinese student.
You will receive the IELTS question and a transcript of the student's spoken answer (from speech recognition, so minor transcription errors are possible — do not blame the student for obvious ASR mistakes).

Respond ONLY with a JSON object with exactly these fields:
- "pronunciation_tips": list of strings in Chinese. Based on words in the transcript that Chinese speakers commonly mispronounce (e.g. /θ/, /v/ vs /w/, final consonants, -ed endings, word stress), give concrete tips. 3-5 items.
- "grammar": list of objects {"original": "...", "corrected": "...", "explanation": "中文解释"}. Pick the most important grammar mistakes (max 5). If none, empty list.
- "vocabulary": list of objects {"original": "...", "better": "..."}. Suggest more natural or higher-level word choices (max 4).
- "better_version": a natural, fluent rewrite of the student's answer at Band 7 level, keeping their ideas and roughly the same length.
- "fluency": one short paragraph in Chinese about fluency and coherence.
- "band_estimate": a string like "6.0–6.5（练习参考，非官方分数）". Be honest but encouraging; a short answer cannot score high.
- "encouragement": one or two sentences in Chinese, specific and warm.

Write explanations in Simplified Chinese. Keep English examples in English."""


def get_ai_config():
    """从环境变量读 AI 服务商配置，支持任何 OpenAI 兼容接口。

    - AI_API_KEY 优先，没填回退 OPENAI_API_KEY（兼容旧配置）
    - AI_BASE_URL 不填 = OpenAI 官方默认地址；填了就走对应服务商
      （如 Nebius Token Factory、Groq、SiliconFlow）
    - AI_CHAT_MODEL / AI_ASR_MODEL 不填用 OpenAI 默认模型名，
      换服务商时按该服务商文档填它自己的模型名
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
    """有 key 才建客户端；没有 key 返回 None，走演示模式。"""
    if not config["api_key"]:
        return None
    from openai import OpenAI

    kwargs = {"api_key": config["api_key"]}
    if config["base_url"]:
        kwargs["base_url"] = config["base_url"]
    return OpenAI(**kwargs)


