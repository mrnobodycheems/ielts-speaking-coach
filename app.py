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


# ---------------------------------------------------------------- 前端页面
# 单页 HTML 直接内嵌在这里（扁平文件结构，方便 GitHub 网页上传，不用 templates/ 文件夹）。
# 里面保留 Jinja 表达式：demo_mode 演示提示、questions 题库 JSON，渲染方式和以前一样。
INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>雅思口语陪练 · IELTS Speaking Coach</title>
<style>
  :root {
    --bg: #f6f7fb; --card: #ffffff; --ink: #1c2333; --muted: #667085;
    --accent: #2563eb; --accent-dark: #1d4ed8; --line: #e4e7f0;
    --good: #067647; --warn-bg: #fffaeb; --warn-ink: #b54708;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--ink);
    font-family: -apple-system, "PingFang SC", "Microsoft YaHei", "Noto Sans SC", sans-serif;
    line-height: 1.6;
  }
  .wrap { max-width: 720px; margin: 0 auto; padding: 20px 16px 48px; }
  header { text-align: center; padding: 18px 0 6px; }
  header h1 { font-size: 26px; margin: 0 0 4px; }
  header p { margin: 0; color: var(--muted); font-size: 14px; }
  .demo-notice {
    background: var(--warn-bg); color: var(--warn-ink);
    border: 1px solid #fedf89; border-radius: 10px;
    padding: 10px 14px; font-size: 14px; margin: 14px 0 0;
  }
  .card {
    background: var(--card); border: 1px solid var(--line);
    border-radius: 14px; padding: 18px; margin-top: 16px;
  }
  .tabs { display: flex; gap: 8px; }
  .tab {
    flex: 1; padding: 10px 0; border-radius: 10px; cursor: pointer;
    border: 1px solid var(--line); background: #fff; font-size: 15px; color: var(--muted);
  }
  .tab.active { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  .topic { color: var(--muted); font-size: 13px; margin-top: 14px; }
  .question { font-size: 19px; font-weight: 600; margin: 4px 0 12px; }
  .hint { color: var(--muted); font-size: 13px; margin: 0 0 6px; }
  button {
    font: inherit; cursor: pointer; border-radius: 10px;
    border: 1px solid var(--line); background: #fff; padding: 10px 16px;
  }
  button:disabled { opacity: .5; cursor: not-allowed; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  .btn-primary:active { background: var(--accent-dark); }
  .btn-record { background: #d92d20; border-color: #d92d20; color: #fff; font-weight: 600; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-top: 12px; }
  .timer { font-variant-numeric: tabular-nums; font-size: 18px; font-weight: 600; min-width: 64px; }
  .recording-dot { color: #d92d20; animation: blink 1s infinite; }
  @keyframes blink { 50% { opacity: .25; } }
  audio { width: 100%; margin-top: 12px; }
  .upload { font-size: 14px; color: var(--muted); margin-top: 14px; }
  .error { color: #b42318; font-size: 14px; margin-top: 10px; min-height: 1em; }
  .loading { color: var(--muted); font-size: 14px; margin-top: 10px; }
  .result h2 { font-size: 17px; margin: 18px 0 6px; }
  .result h2:first-child { margin-top: 0; }
  .result ul { margin: 6px 0; padding-left: 20px; }
  .result li { margin: 4px 0; }
  .transcript, .better {
    background: #f2f4fb; border-radius: 10px; padding: 12px 14px; font-size: 15px;
  }
  .strike { text-decoration: line-through; color: #b42318; }
  .fixed { color: var(--good); font-weight: 600; }
  .explain { color: var(--muted); font-size: 14px; }
  .band {
    display: inline-block; background: #eef4ff; color: var(--accent-dark);
    border-radius: 999px; padding: 4px 14px; font-weight: 700; font-size: 17px;
  }
  .history-item { border-top: 1px solid var(--line); padding: 10px 0; font-size: 14px; }
  .history-item:first-of-type { border-top: none; }
  .history-meta { color: var(--muted); font-size: 13px; }
  footer { text-align: center; color: var(--muted); font-size: 13px; margin-top: 28px; }
  [hidden] { display: none !important; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>🎤 雅思口语陪练</h1>
    <p>IELTS Speaking Coach · 录一段回答，AI 帮你挑发音、语法和用词</p>
  </header>

  {% if demo_mode %}
  <div class="demo-notice">演示模式：服务器还没配置 OpenAI API key，提交后会返回一份示例反馈。配置好 key 后即可分析你自己的录音。</div>
  {% endif %}

  <section class="card">
    <div class="tabs" role="tablist">
      <button class="tab active" data-part="1">Part 1 日常</button>
      <button class="tab" data-part="2">Part 2 话题卡</button>
      <button class="tab" data-part="3">Part 3 讨论</button>
    </div>
    <div class="topic" id="topic"></div>
    <p class="question" id="question"></p>
    <p class="hint" id="partHint"></p>
    <button id="newQuestion" type="button">🔀 换一题</button>
  </section>

  <section class="card">
    <div class="row" style="margin-top:0">
      <button id="recordBtn" class="btn-record" type="button">● 开始录音</button>
      <span class="timer" id="timer">00:00</span>
      <span id="recState"></span>
    </div>
    <audio id="playback" controls hidden></audio>
    <div class="upload">
      录不了音？也可以直接上传音频文件：
      <input type="file" id="fileInput" accept="audio/*">
    </div>
    <div class="row">
      <button id="submitBtn" class="btn-primary" type="button" disabled>提交分析</button>
      <span class="loading" id="loading" hidden>正在听你的录音并生成反馈，稍等几秒…</span>
    </div>
    <div class="error" id="error"></div>
  </section>

  <section class="card result" id="result" hidden>
    <h2>📝 你的回答（转写）</h2>
    <div class="transcript" id="rTranscript"></div>

    <h2>🔊 发音提示</h2>
    <ul id="rPronunciation"></ul>

    <h2>✏️ 语法纠正</h2>
    <ul id="rGrammar"></ul>

    <h2>💬 词汇升级</h2>
    <ul id="rVocabulary"></ul>

    <h2>✨ 更地道的说法</h2>
    <div class="better" id="rBetter"></div>

    <h2>🌊 流利度点评</h2>
    <p id="rFluency"></p>

    <h2>🎯 参考分数</h2>
    <p><span class="band" id="rBand"></span></p>
    <p id="rEncouragement"></p>
  </section>

  <section class="card" id="historyCard" hidden>
    <h2 style="font-size:17px;margin:0 0 6px">🗂️ 练习记录</h2>
    <div id="history"></div>
  </section>

  <footer>练习反馈由 AI 生成，参考分数不是雅思官方成绩。</footer>
</div>

<script>
const QUESTIONS = {{ questions | tojson }};
const PART_HINTS = {
  1: "Part 1：日常话题，回答 20–40 秒就好，说清楚理由。",
  2: "Part 2：话题卡，先想 1 分钟，再讲 1–2 分钟，尽量讲满。",
  3: "Part 3：抽象讨论，给观点 + 理由 + 例子，讲 40–60 秒。"
};
const MAX_SECONDS = 120;

let currentPart = 1;
let currentQuestion = null;
let audioBlob = null;      // 录好的或上传的音频
let audioName = "recording.webm";
let mediaRecorder = null;
let chunks = [];
let timerId = null;
let seconds = 0;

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
  $("topic").textContent = "话题：" + next.topic;
  $("question").textContent = next.question;
  $("partHint").textContent = PART_HINTS[currentPart];
}

document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    tab.classList.add("active");
    currentPart = parseInt(tab.dataset.part, 10);
    pickQuestion();
  });
});
$("newQuestion").addEventListener("click", pickQuestion);

function fmt(s) {
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}

function setAudio(blob, name) {
  audioBlob = blob;
  audioName = name;
  const player = $("playback");
  player.src = URL.createObjectURL(blob);
  player.hidden = false;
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
      $("recordBtn").textContent = "● 重新录音";
      $("recState").innerHTML = "";
      const type = mediaRecorder.mimeType || "audio/webm";
      const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
      setAudio(new Blob(chunks, { type }), "recording." + ext);
    };
    mediaRecorder.start();
    seconds = 0;
    $("timer").textContent = fmt(0);
    $("recordBtn").textContent = "■ 停止录音";
    $("recState").innerHTML = '<span class="recording-dot">●</span> 录音中…';
    timerId = setInterval(() => {
      seconds += 1;
      $("timer").textContent = fmt(seconds);
      if (seconds >= MAX_SECONDS && mediaRecorder.state === "recording") mediaRecorder.stop();
    }, 1000);
  } catch (err) {
    $("error").textContent = "打不开麦克风，请允许浏览器使用麦克风，或者改用下面的上传音频。";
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
    "<li>这次没挑出发音问题，继续保持。</li>";
  $("rGrammar").innerHTML =
    (data.grammar || []).map(g =>
      "<li><span class='strike'>" + esc(g.original) + "</span> → " +
      "<span class='fixed'>" + esc(g.corrected) + "</span>" +
      (g.explanation ? "<div class='explain'>" + esc(g.explanation) + "</div>" : "") +
      "</li>").join("") ||
    "<li>没有发现明显语法错误，很好。</li>";
  $("rVocabulary").innerHTML =
    (data.vocabulary || []).map(v =>
      "<li>" + esc(v.original) + " → <span class='fixed'>" + esc(v.better) + "</span></li>"
    ).join("") || "<li>用词已经比较自然了。</li>";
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
    date: new Date().toLocaleString("zh-CN"),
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
    "<div class='history-meta'>" + esc(item.date) + " · 参考分 " + esc(item.band) + "</div></div>"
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
  try {
    const resp = await fetch("/analyze", { method: "POST", body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "分析失败，请稍后再试。");
    renderResult(data);
    saveHistory(data);
  } catch (err) {
    $("error").textContent = err.message || "网络出了点问题，请稍后再试。";
  } finally {
    $("loading").hidden = true;
    $("submitBtn").disabled = false;
  }
});

pickQuestion();
renderHistory();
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
        return jsonify({"error": "没有收到音频，请先录音或选择一个音频文件。"}), 400

    audio_file = request.files["audio"]
    question = request.form.get("question", "").strip()

    config = get_ai_config()
    client = get_ai_client(config)
    if client is None:
        # 演示模式：不调用 API，返回示例反馈，方便测界面
        result = dict(DEMO_FEEDBACK)
        result["demo"] = True
        result["question"] = question
        return jsonify(result)

    # 保存到临时文件（转写接口需要文件对象，保留扩展名帮助识别格式）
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
            return jsonify({"error": "没有听清这段录音，请靠近麦克风再录一次。"}), 422

        completion = client.chat.completions.create(
            model=config["chat_model"],
            response_format={"type": "json_object"},
            temperature=0.4,
            messages=[
                {"role": "system", "content": FEEDBACK_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"IELTS question: {question}\n\nStudent's answer transcript:\n{transcript}",
                },
            ],
        )
        feedback = json.loads(completion.choices[0].message.content)
    except Exception as exc:  # API 报错、网络问题等，统一给中文提示
        app.logger.exception("analyze failed")
        return jsonify({"error": f"分析失败了，请稍后再试。（{type(exc).__name__}）"}), 502
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    feedback["transcript"] = transcript
    feedback["question"] = question
    feedback["demo"] = False
    return jsonify(feedback)


@app.errorhandler(413)
def too_large(_err):
    return jsonify({"error": "音频文件太大了，请控制在 25MB 以内（录音别超过 2 分钟）。"}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
