# /// script
# requires-python = ">=3.10"
# dependencies = ["fastapi>=0.110", "uvicorn>=0.29", "openai>=1.30", "python-dotenv>=1.0"]
# ///
"""MiroFish-lite: a classroom port of MiroFish (666ghj/MiroFish) onto RNGD.

Keeps MiroFish's five stages — seed -> knowledge graph -> personas -> social
simulation (with god's-eye variable injection) -> report / agent interviews —
but swaps its two heavy dependencies for things that run beside furiosa-llm:

  * LLM: any OpenAI-compatible endpoint (furiosa-llm serve). Only base_url,
    api_key and model change, exactly as in upstream MiroFish.
  * Memory: upstream needs Zep Cloud (it rejects self-hosted Zep). Here each
    agent keeps an in-process memory list, which is enough for interviews.
  * Simulation: upstream uses camel-oasis. Here a round is one concurrent
    burst of short chat requests, one per active agent — the load shape that
    makes tokens/J interesting.

Run:  uv run server.py          (reads ../.env, serves http://localhost:7860)
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import shlex
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")
load_dotenv(HERE / ".env")

BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("LLM_API_KEY", "dummy")
MODEL = os.environ.get("LLM_MODEL_NAME", "")
DEVICE_LABEL = os.environ.get("DEVICE_LABEL", "RNGD")
JSON_MODE = os.environ.get("LLM_JSON_MODE", "0") == "1"
# reasoning models (gpt-oss): reasoning tokens count against max_tokens, so keep effort low and add headroom
REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "")
REASONING_HEADROOM = int(os.environ.get("LLM_REASONING_HEADROOM", "400" if REASONING_EFFORT else "0"))
POWER_BACKEND = os.environ.get("POWER_BACKEND", "")  # rngd | nvidia | "" (off)
POWER_DEVICES = os.environ.get("POWER_DEVICES", "all")
POWER_SSH = os.environ.get("POWER_SSH", "")  # e.g. rngd-host; empty = sample locally
POWER_PYTHON = os.environ.get("POWER_PYTHON", "python3")
SAMPLER = HERE.parents[2] / "common" / "power-meter" / "sampler.py"
RUNS_DIR = HERE / "runs"

client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=180, max_retries=0)


# ── event bus (one SSE stream drives the whole UI) ──────────────────────────

subscribers: set[asyncio.Queue] = set()


def publish(event: str, data) -> None:
    msg = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
    for q in list(subscribers):
        if q.qsize() < 5000:
            q.put_nowait(msg)


def log(text: str, level: str = "info") -> None:
    publish("log", {"t": time.time(), "level": level, "text": text})


# ── metrics + power ─────────────────────────────────────────────────────────


class Meter:
    def __init__(self) -> None:
        self.reset()
        self.watts: float | None = None
        self.watts_per_dev: list[float] = []
        self.power_status = "off" if not POWER_BACKEND else "starting"

    def reset(self) -> None:
        self.t0 = time.time()
        self.requests = 0
        self.failed = 0
        self.inflight = 0
        self.peak_inflight = 0
        self.in_tokens = 0
        self.out_tokens = 0
        self.latencies: deque[float] = deque(maxlen=500)
        self.window: deque[tuple[float, int]] = deque()  # (t, out_tokens) for tok/s
        self.energy_j = 0.0
        self.last_power_t: float | None = None

    def done(self, latency: float, tin: int, tout: int) -> None:
        self.requests += 1
        self.in_tokens += tin
        self.out_tokens += tout
        self.latencies.append(latency)
        self.window.append((time.time(), tout))

    def on_power(self, ts: float, watts: list[float]) -> None:
        total = sum(watts)
        busy = self.inflight > 0 or bool(world.task and not world.task.done())
        if busy and self.last_power_t is not None and self.watts is not None:
            dt = min(ts - self.last_power_t, 5.0)
            if dt > 0:
                self.energy_j += 0.5 * (self.watts + total) * dt  # trapezoid
        self.last_power_t = ts
        self.watts, self.watts_per_dev = total, watts
        self.power_status = "live"

    def snapshot(self) -> dict:
        now = time.time()
        while self.window and now - self.window[0][0] > 5:
            self.window.popleft()
        span = max(1e-6, now - self.t0)
        lat = sorted(self.latencies)
        return {
            "device": DEVICE_LABEL,
            "model": MODEL,
            "elapsed": span,
            "requests": self.requests,
            "failed": self.failed,
            "inflight": self.inflight,
            "peak_inflight": self.peak_inflight,
            "in_tokens": self.in_tokens,
            "out_tokens": self.out_tokens,
            "tok_s": sum(n for _, n in self.window) / 5.0,
            "tok_s_avg": self.out_tokens / span,
            "lat_p50": lat[len(lat) // 2] if lat else None,
            "lat_p90": lat[int(len(lat) * 0.9)] if lat else None,
            "watts": self.watts,
            "watts_per_dev": self.watts_per_dev,
            "energy_j": self.energy_j if self.watts is not None else None,
            "tok_per_j": (self.out_tokens / self.energy_j) if self.energy_j > 0 else None,
            "power_status": self.power_status,
        }


meter = Meter()


async def power_loop() -> None:
    if not POWER_BACKEND:
        return
    remote = f"{POWER_PYTHON} -u - {POWER_BACKEND} {POWER_DEVICES} 0.5"
    if POWER_SSH:
        cmd = ["ssh", "-o", "ClearAllForwardings=yes", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=5",
               "-o", "ServerAliveCountMax=2", POWER_SSH, remote]
    else:
        cmd = shlex.split(remote)
    while True:
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            proc.stdin.write(SAMPLER.read_bytes())
            proc.stdin.close()
            while True:
                try:  # watchdog: a silent ssh (network blip) must not freeze the last reading as "live"
                    line = await asyncio.wait_for(proc.stdout.readline(), timeout=5)
                except asyncio.TimeoutError:
                    proc.kill()
                    meter.power_status = "error: no sample for 5s, reconnecting"
                    break
                if not line:
                    err = (await proc.stderr.read()).decode().strip().splitlines()
                    meter.power_status = "error: " + (err[-1] if err else f"exit {proc.returncode}")
                    break
                parts = line.decode().split()
                if len(parts) >= 2:
                    meter.on_power(float(parts[0]), [float(x) for x in parts[1:]])
        except Exception as e:  # keep the demo alive without power numbers
            meter.power_status = f"error: {e}"
        meter.watts = None
        meter.last_power_t = None
        await asyncio.sleep(2)


async def metrics_loop() -> None:
    while True:
        publish("metrics", meter.snapshot())
        await asyncio.sleep(1)


# ── LLM helpers ─────────────────────────────────────────────────────────────


def parse_json(text: str):
    text = re.sub(r"<think>[\s\S]*?</think>", "", text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", text):
        try:
            return dec.raw_decode(text[m.start():])[0]
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no JSON in model output: {text[:200]!r}")


def _reasoning_kw() -> dict:
    return {"extra_body": {"reasoning_effort": REASONING_EFFORT}} if REASONING_EFFORT else {}


async def chat(messages: list[dict], max_tokens: int = 256, temperature: float = 0.8, json_out: bool = False) -> str:
    kw = _reasoning_kw()
    if json_out and JSON_MODE:
        kw["response_format"] = {"type": "json_object"}
    for attempt in range(2):
        meter.inflight += 1
        meter.peak_inflight = max(meter.peak_inflight, meter.inflight)
        t = time.time()
        try:
            r = await client.chat.completions.create(
                model=MODEL, messages=messages, max_tokens=max_tokens + REASONING_HEADROOM, temperature=temperature, **kw
            )
            u = r.usage
            meter.done(time.time() - t, u.prompt_tokens if u else 0, u.completion_tokens if u else 0)
            return r.choices[0].message.content or ""
        except Exception as e:
            meter.failed += 1
            if attempt == 1:
                raise
            log(f"LLM 요청 실패, 재시도: {e}", "warn")
            await asyncio.sleep(1)
        finally:
            meter.inflight -= 1
    return ""


async def chat_json(messages: list[dict], max_tokens: int = 512, temperature: float = 0.7):
    last: Exception | None = None
    for _ in range(2):
        try:
            return parse_json(await chat(messages, max_tokens, temperature, json_out=True))
        except ValueError as e:
            last = e
    raise last  # type: ignore[misc]


async def chat_stream(messages: list[dict], max_tokens: int = 1200, temperature: float = 0.6):
    meter.inflight += 1
    meter.peak_inflight = max(meter.peak_inflight, meter.inflight)
    t = time.time()
    tout = tin = 0
    try:
        stream = await client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=max_tokens + REASONING_HEADROOM,
            temperature=temperature,
            stream=True,
            stream_options={"include_usage": True},
            **_reasoning_kw(),
        )
        async for ch in stream:
            if ch.usage:
                tin, tout = ch.usage.prompt_tokens, ch.usage.completion_tokens
            if ch.choices and ch.choices[0].delta.content:
                if not ch.usage:
                    tout += 1  # fallback estimate: one token per chunk
                yield ch.choices[0].delta.content
        meter.done(time.time() - t, tin, tout)
    except Exception:
        meter.failed += 1
        raise
    finally:
        meter.inflight -= 1


# ── domain ──────────────────────────────────────────────────────────────────

STANCES = ("supportive", "neutral", "opposing", "observer")


@dataclass
class Agent:
    id: int
    name: str
    handle: str
    age: int
    occupation: str
    bio: str
    stance: float  # -1 opposing .. +1 supportive
    activity: float
    influence: float
    entity: str | None = None
    openness: float = 0.5  # how far a shift moves the stance
    kind: str = "person"  # person | org
    stance0: float = 0.0
    follows: list[int] = field(default_factory=list)
    memory: list[str] = field(default_factory=list)
    posts: int = 0
    tags: list[str] = field(default_factory=list)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("memory")
        return d


@dataclass
class Post:
    id: int
    round: int
    author: int  # -1 = god's-eye breaking news
    content: str
    kind: str = "post"  # post | reply | repost | news
    parent: int | None = None
    likes: int = 0
    reposts: int = 0
    replies: int = 0
    stance: float = 0.0


class World:
    def __init__(self) -> None:
        self.seed = ""
        self.question = ""
        self.graph: dict = {"entities": [], "relations": []}
        self.agents: list[Agent] = []
        self.posts: list[Post] = []
        self.round = 0
        self.pending_news: list[str] = []
        self.injections: list[dict] = []
        self.history: list[dict] = []  # per-round stance stats
        self.task: asyncio.Task | None = None
        self.stop = False
        self.report = ""
        self.run_meta: dict = {}

    def snapshot(self) -> dict:
        return {
            "seed": self.seed,
            "question": self.question,
            "graph": self.graph,
            "agents": [a.public() for a in self.agents],
            "posts": [asdict(p) for p in self.posts[-300:]],
            "round": self.round,
            "history": self.history,
            "injections": self.injections,
            "running": bool(self.task and not self.task.done()),
            "report": self.report,
        }


world = World()


def stance_label(s: float) -> str:
    return "찬성" if s > 0.25 else "반대" if s < -0.25 else "중립"


def stance_words(s: float) -> str:
    if abs(s) <= 0.25:
        return "중립 (양쪽 다 일리가 있다고 봄)"
    return ("강한 " if abs(s) > 0.6 else "약한 ") + ("지지" if s > 0 else "반대")


def openness_words(o: float) -> str:
    return "남의 말에 잘 설득되는 편이다" if o > 0.7 else "웬만해선 생각을 바꾸지 않는다" if o < 0.35 else "좋은 논거에는 생각을 고친다"


def stance_stats(rnd: int) -> dict:
    xs = [a.stance for a in world.agents]
    n = max(1, len(xs))
    return {
        "round": rnd,
        "mean": sum(xs) / n,
        "support": sum(x > 0.25 for x in xs) / n,
        "oppose": sum(x < -0.25 for x in xs) / n,
        "neutral": sum(-0.25 <= x <= 0.25 for x in xs) / n,
        "posts": len(world.posts),
    }


def sim_clock(rnd: int) -> str:
    h = 8 + 2 * (rnd - 1)
    return f"Day {h // 24 + 1} {h % 24:02d}:00"


# ── stage 1: knowledge graph ────────────────────────────────────────────────

GRAPH_SYS = (
    "너는 뉴스/보고서에서 여론 시뮬레이션에 쓸 지식 그래프를 뽑는 분석가다. "
    "반드시 JSON 하나만 출력한다."
)
GRAPH_USER = """다음 시드 자료에서 여론에 영향을 줄 핵심 개체와 관계를 추출해라.

[예측 질문]
{question}

[시드 자료]
{seed}

출력 JSON 형식:
{{"summary": "자료 요약 2문장",
  "entities": [{{"id": "e1", "name": "이름", "type": "Person|Organization|Group|Media|Policy|Place|Event", "summary": "한 줄 설명", "stance_hint": "supportive|neutral|opposing|observer"}}],
  "relations": [{{"source": "e1", "target": "e2", "label": "관계(동사구, 짧게)"}}]}}
개체 8~14개, 관계 10~20개. 이름과 설명은 한국어."""


async def build_graph(seed: str, question: str) -> dict:
    g = await chat_json(
        [{"role": "system", "content": GRAPH_SYS}, {"role": "user", "content": GRAPH_USER.format(seed=seed[:6000], question=question)}],
        max_tokens=1800,
        temperature=0.3,
    )
    ents = [e for e in g.get("entities", []) if isinstance(e, dict) and e.get("id") and e.get("name")]
    ids = {e["id"] for e in ents}
    rels = [r for r in g.get("relations", []) if isinstance(r, dict) and r.get("source") in ids and r.get("target") in ids]
    return {"summary": g.get("summary", ""), "entities": ents, "relations": rels}


# ── stage 2: personas ───────────────────────────────────────────────────────

PERSONA_SYS = "너는 소셜미디어 여론 시뮬레이션용 사용자 페르소나를 만드는 전문가다. 현실적이고 서로 다른 사람들을 만든다. 반드시 JSON 하나만 출력한다."
PERSONA_USER = """[이슈 요약]
{summary}
[예측 질문]
{question}

아래 {n}명의 SNS 사용자 페르소나를 만들어라.
{slots}

출력 JSON: {{"agents": [{{"name": "실명 느낌의 한국 이름(기관이면 기관명)", "handle": "영문 아이디", "age": 숫자, "occupation": "직업", "bio": "성격·가치관·말투가 드러나는 1~2문장", "stance": "supportive|neutral|opposing|observer", "sentiment_bias": -1.0~1.0, "activity_level": 0.1~1.0, "influence_weight": 0.5~5.0, "tags": ["관심사 키워드 2~3개"]}}]}}
slots 순서대로 정확히 {n}개."""

CROWD = [
    "20대 대학생", "30대 직장인", "40대 자영업자", "50대 공무원", "60대 은퇴자", "대학원생 연구자",
    "스타트업 개발자", "고등학교 교사", "프리랜서 디자이너", "학부모", "지방 거주 청년", "언론사 기자",
    "시민단체 활동가", "중소기업 대표", "간호사", "유튜버", "법조인", "경제 칼럼니스트", "취업준비생", "대기업 임원",
]


async def make_personas(n: int) -> list[Agent]:
    ents = [e for e in world.graph["entities"] if e.get("type") in ("Person", "Organization", "Group", "Media")]
    slots: list[tuple[str, dict | None]] = []
    for e in ents[: max(0, min(len(ents), n // 3))]:
        slots.append((f"- 그래프 개체 '{e['name']}'({e['type']}) 본인 또는 대변인 계정: {e.get('summary', '')}", e))
    while len(slots) < n:
        slots.append((f"- 일반 시민: {random.choice(CROWD)}", None))
    random.shuffle(slots)

    batches = [slots[i : i + 6] for i in range(0, len(slots), 6)]
    summary = world.graph.get("summary") or world.seed[:400]

    async def one(batch):
        msg = PERSONA_USER.format(summary=summary, question=world.question, n=len(batch), slots="\n".join(s for s, _ in batch))
        try:
            out = await chat_json([{"role": "system", "content": PERSONA_SYS}, {"role": "user", "content": msg}], max_tokens=1600)
            items = out.get("agents", out) if isinstance(out, dict) else out
        except Exception as e:
            log(f"페르소나 배치 실패: {e}", "warn")
            items = []
        # the model sometimes skips the "agents" wrapper: {"personas": [...]}, or one bare agent object
        if isinstance(items, dict):
            lists = [v for v in items.values() if isinstance(v, list)]
            items = lists[0] if lists else ([items] if "name" in items else [])
        if not isinstance(items, list):
            items = []
        return list(zip(batch, items[: len(batch)]))

    agents: list[Agent] = []
    for coro in asyncio.as_completed([one(b) for b in batches]):
        for (slot, ent), p in await coro:
            if not isinstance(p, dict):
                continue
            stance_s = str(p.get("stance", "neutral"))
            base = {"supportive": 0.6, "opposing": -0.6}.get(stance_s, 0.0)
            bias = _f(p.get("sentiment_bias"), 0.0)
            a = Agent(
                id=len(agents),
                name=str(p.get("name", f"user{len(agents)}"))[:24],
                handle=re.sub(r"[^A-Za-z0-9_]", "", str(p.get("handle", "")))[:16] or f"user{len(agents)}",
                age=int(_f(p.get("age"), 30)),
                occupation=str(p.get("occupation", ""))[:30],
                bio=str(p.get("bio", ""))[:200],
                stance=_clip(0.7 * base + 0.3 * bias + random.uniform(-0.1, 0.1)),
                activity=_clip(_f(p.get("activity_level"), 0.5), 0.1, 1.0),
                influence=_clip(_f(p.get("influence_weight"), 1.0), 0.3, 5.0),
                entity=ent["name"] if ent else None,
                openness=0.2 if ent else round(random.uniform(0.3, 1.0), 2),
                kind="org" if ent and ent.get("type") in ("Organization", "Group", "Media") else "person",
                tags=[str(t)[:12] for t in (p.get("tags") or []) if t][:3] if isinstance(p.get("tags"), list) else [],
            )
            a.stance0 = a.stance
            agents.append(a)
            publish("agent", a.public())
    # follow graph: influence-weighted, a handful each
    for a in agents:
        others = [b for b in agents if b.id != a.id]
        k = min(len(others), 6)
        weights = [b.influence for b in others]
        a.follows = list({b.id for b in random.choices(others, weights=weights, k=k)})
    return agents


def _f(x, d: float) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return d


def _clip(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ── stage 3: simulation ─────────────────────────────────────────────────────

ACT_SYS = """너는 SNS 사용자 '{name}'(@{handle})이다. {age}세, {occupation}. {bio}
{entity}시드 자료의 핵심 안(정책·결정)에 대한 지금 너의 입장: {stance_word}. 너는 {openness_word}.
너의 성격과 입장에 맞게 행동하라. 글은 한국어 트윗처럼 짧고(120자 이내) 개성 있게 쓴다. 반드시 JSON 하나만 출력한다."""

ACT_USER = """[이슈] {question}
[시각] {clock}
{news}[내 최근 기억]
{memory}

[내 타임라인]
{feed}

행동 하나를 고르라: post(새 글) / reply(타임라인 글에 답글) / repost(공유) / like(좋아요) / idle(아무것도 안 함).
출력 JSON: {{"action": "post|reply|repost|like|idle", "target": 타임라인 글 번호 또는 null, "content": "글 내용(post/reply일 때만)", "shift": 입장 이동(-1.0~1.0), "thought": "속마음 한 문장"}}
shift: 이번에 본 글·속보·기억 때문에 생각이 움직인 방향과 크기. +는 지지 쪽, -는 반대 쪽, 그대로면 0. 설득력 있는 논거나 상황을 바꾸는 속보를 봤다면 솔직하게 움직여라."""


def feed_for(a: Agent, k: int = 7) -> list[Post]:
    cands = [p for p in world.posts[-400:] if p.author != a.id]
    follows = set(a.follows)

    def score(p: Post) -> float:
        au = world.agents[p.author] if p.author >= 0 else None
        s = 0.6 * (p.likes + 2 * p.reposts + 2 * p.replies)
        s += 2.0 * (au.influence if au else 3)
        s += 4.0 if p.author in follows else 0
        s += 6.0 if p.kind == "news" else 0
        s -= 2.5 * (world.round - p.round)
        return s + random.uniform(0, 2)

    return sorted(cands, key=score, reverse=True)[:k]


def fmt_post(p: Post) -> str:
    if p.author < 0:
        who = "[속보]"
    else:
        au = world.agents[p.author]
        who = f"@{au.handle}({au.occupation})"
    ref = f" ↪#{p.parent}에 답글" if p.kind == "reply" else " 🔁공유" if p.kind == "repost" else ""
    return f"#{p.id} {who}{ref}: {p.content}  ❤{p.likes} 🔁{p.reposts} 💬{p.replies}"


async def agent_step(a: Agent, news: list[str]) -> None:
    feed = feed_for(a)
    sys = ACT_SYS.format(
        name=a.name,
        handle=a.handle,
        age=a.age,
        occupation=a.occupation,
        bio=a.bio,
        entity=f"너는 '{a.entity}'을(를) 대표한다. " if a.entity else "",
        stance_word=stance_words(a.stance),
        openness_word=openness_words(a.openness),
    )
    user = ACT_USER.format(
        question=world.question,
        clock=sim_clock(world.round),
        news="".join(f"[속보] {n}\n" for n in news),
        memory="\n".join(f"- {m}" for m in a.memory[-6:]) or "- (아직 없음)",
        feed="\n".join(fmt_post(p) for p in feed) or "(비어 있음 — 첫 글을 써도 된다)",
    )
    try:
        out = await chat_json([{"role": "system", "content": sys}, {"role": "user", "content": user}], max_tokens=220, temperature=0.9)
    except Exception as e:
        log(f"@{a.handle} 행동 실패: {e}", "warn")
        return
    if not isinstance(out, dict):
        return
    act = str(out.get("action", "idle")).lower()
    content = str(out.get("content") or "").strip()[:200]
    target = out.get("target")
    try:
        target = int(str(target).lstrip("#")) if target not in (None, "", "null") else None
    except ValueError:
        target = None
    tp = next((p for p in world.posts if p.id == target), None)
    old = a.stance
    shift = _f(out.get("shift"), _f(out.get("stance"), old) - old)
    a.stance = _clip(old + _clip(shift, -0.6, 0.6) * a.openness)
    thought = str(out.get("thought") or "")[:120]

    ev = {"agent": a.id, "action": act, "stance": a.stance, "delta": a.stance - old, "thought": thought, "round": world.round}
    if act in ("post", "reply") and content:
        kind = "reply" if act == "reply" and tp else "post"
        p = Post(len(world.posts), world.round, a.id, content, kind, tp.id if kind == "reply" else None, stance=a.stance)
        world.posts.append(p)
        a.posts += 1
        if kind == "reply":
            tp.replies += 1
            _notify(tp, f"@{a.handle}이(가) 내 글 #{tp.id}에 답글: {content[:60]}")
        a.memory.append(f"[{sim_clock(world.round)}] 내가 {'답글' if kind == 'reply' else '글'} 씀: {content[:80]}")
        ev["post"] = asdict(p)
    elif act == "repost" and tp:
        tp.reposts += 1
        p = Post(len(world.posts), world.round, a.id, tp.content, "repost", tp.id, stance=a.stance)
        world.posts.append(p)
        _notify(tp, f"@{a.handle}이(가) 내 글 #{tp.id}을 공유함")
        a.memory.append(f"[{sim_clock(world.round)}] #{tp.id} 공유: {tp.content[:60]}")
        ev["post"] = asdict(p)
        ev["target"] = asdict(tp)
    elif act == "like" and tp:
        tp.likes += 1
        a.memory.append(f"[{sim_clock(world.round)}] #{tp.id}에 좋아요: {tp.content[:60]}")
        ev["target"] = asdict(tp)
    else:
        ev["action"] = "idle"
    if abs(a.stance - old) >= 0.2:
        a.memory.append(f"[{sim_clock(world.round)}] 생각이 바뀜({stance_label(old)}→{stance_label(a.stance)}): {thought}")
    a.memory = a.memory[-20:]
    publish("action", ev)


def _notify(p: Post, text: str) -> None:
    if p.author >= 0:
        world.agents[p.author].memory.append(text)


async def run_simulation(rounds: int, concurrency: int) -> None:
    sem = asyncio.Semaphore(concurrency)
    meter.reset()
    world.stop = False
    t0 = time.time()
    world.run_meta = {"agents": len(world.agents), "rounds": rounds, "concurrency": concurrency, "started": t0}
    if not world.history:
        world.history.append(stance_stats(0))
        publish("round_end", world.history[-1])

    async def guarded(a: Agent, news: list[str]):
        async with sem:
            if not world.stop:
                await agent_step(a, news)

    start = world.round
    try:
        for _ in range(rounds):
            if world.stop:
                break
            world.round += 1
            news = world.pending_news[:]
            world.pending_news.clear()
            for n in news:
                p = Post(len(world.posts), world.round, -1, n, "news")
                world.posts.append(p)
                publish("action", {"agent": -1, "action": "news", "post": asdict(p), "round": world.round})
            boost = 0.25 if news else 0.0
            active = [a for a in world.agents if random.random() < min(1.0, a.activity + boost)]
            if not active:
                active = random.sample(world.agents, max(1, len(world.agents) // 4))
            publish("round_start", {"round": world.round, "clock": sim_clock(world.round), "active": [a.id for a in active]})
            log(f"라운드 {world.round} ({sim_clock(world.round)}) — 활성 에이전트 {len(active)}명, 동시 요청 최대 {concurrency}")
            tr = time.time()
            await asyncio.gather(*(guarded(a, news) for a in active))
            world.history.append(stance_stats(world.round))
            publish("round_end", {**world.history[-1], "seconds": time.time() - tr})
    finally:
        snap = meter.snapshot()
        world.run_meta.update(rounds_done=world.round - start, seconds=time.time() - t0, metrics=snap)
        _save_run()
        publish("sim_done", world.run_meta)
        log(f"시뮬레이션 종료 — {snap['requests']} 요청, 출력 {snap['out_tokens']} 토큰, {world.run_meta['seconds']:.1f}s")


def _save_run() -> None:
    RUNS_DIR.mkdir(exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + f"-{DEVICE_LABEL}.json"
    rec = {"device": DEVICE_LABEL, "model": MODEL, "base_url": BASE_URL, **world.run_meta}
    (RUNS_DIR / name).write_text(json.dumps(rec, ensure_ascii=False, indent=2))


# ── stage 4/5: report + interview ───────────────────────────────────────────

REPORT_SYS = "너는 군집지능 시뮬레이션 결과로 미래를 예측하는 분석가다. 시뮬레이션 데이터에 근거해서만 쓴다. 한국어 마크다운으로 쓴다."


def report_context() -> str:
    top = sorted((p for p in world.posts if p.kind in ("post", "reply")), key=lambda p: p.likes + 2 * p.reposts + 2 * p.replies, reverse=True)[:10]
    movers = sorted(world.agents, key=lambda a: abs(a.stance - a.stance0), reverse=True)[:6]
    hist = "\n".join(
        f"- R{h['round']}: 평균 {h['mean']:+.2f}, 찬성 {h['support']:.0%}, 중립 {h['neutral']:.0%}, 반대 {h['oppose']:.0%}" for h in world.history
    )
    inj = "\n".join(f"- R{i['round']} 이전 주입: {i['text']}" for i in world.injections) or "- 없음"
    return f"""[예측 질문] {world.question}
[시드 요약] {world.graph.get('summary') or world.seed[:500]}
[참여 에이전트] {len(world.agents)}명, 총 {world.round} 라운드, 게시물 {len(world.posts)}개
[라운드별 입장 분포]
{hist}
[신의 시점 변수 주입]
{inj}
[참여도 상위 게시물]
""" + "\n".join(fmt_post(p) for p in top) + "\n[입장이 가장 많이 바뀐 에이전트]\n" + "\n".join(
        f"- @{a.handle}({a.occupation}): {a.stance0:+.2f}→{a.stance:+.2f}. 최근 기억: {' / '.join(a.memory[-2:])}" for a in movers
    )


REPORT_USER = """{ctx}

위 데이터로 예측 리포트를 써라. 형식을 정확히 지켜라 (표는 쓰지 마라):
# 리포트 제목 (예측 내용을 담은 한 줄)
> 핵심 결론을 담은 부제 한 문장
## 01 여론의 출발점
## 02 전환점과 흐름 (라운드별 변화)
## 03 진영과 대표 목소리
## 04 변수 주입의 효과
## 05 예측과 신뢰도
각 섹션은 필요하면 ### 소제목, 2~4문장 단락, 그리고 시뮬레이션 게시물 인용을 > "인용문" — @아이디 형식으로 넣는다.
입장 점수는 +가 시드 자료의 핵심 안 지지, -가 반대다. 평균이나 비율 변화가 0.05/5%p 미만이면 '거의 변화 없음'이라고 쓰고 과장하지 마라.
전체 1000자~1600자."""


class SeedReq(BaseModel):
    seed: str
    question: str


class AgentsReq(BaseModel):
    n: int = 30


class SimReq(BaseModel):
    rounds: int = 6
    concurrency: int = 64


class InjectReq(BaseModel):
    text: str


class InterviewReq(BaseModel):
    agent: int
    message: str
    history: list[dict] = []


app = FastAPI(title="MiroFish-lite on RNGD")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.on_event("startup")
async def _startup() -> None:
    asyncio.create_task(metrics_loop())
    asyncio.create_task(power_loop())


@app.get("/")
async def index():
    return FileResponse(HERE / "static" / "index.html")


@app.get("/api/config")
async def config():
    samples = {p.stem: p.read_text() for p in sorted((HERE / "samples").glob("*.md"))}
    return {"model": MODEL, "base_url": BASE_URL, "device": DEVICE_LABEL, "power": POWER_BACKEND or None, "samples": samples}


@app.get("/api/models")
async def models():
    try:
        r = await client.models.list()
        return {"ok": True, "models": [m.id for m in r.data]}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.get("/api/state")
async def state():
    return world.snapshot()


@app.get("/api/events")
async def events():
    q: asyncio.Queue = asyncio.Queue()
    subscribers.add(q)

    async def gen():
        try:
            yield "retry: 2000\n\n"
            while True:
                try:
                    yield await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            subscribers.discard(q)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _busy() -> None:
    if world.task and not world.task.done():
        raise HTTPException(409, "시뮬레이션이 실행 중입니다")


@app.post("/api/graph")
async def api_graph(req: SeedReq):
    _busy()
    global world
    world = World()
    world.seed, world.question = req.seed, req.question
    meter.reset()
    log("시드 자료에서 지식 그래프 추출 중…")
    try:
        world.graph = await build_graph(req.seed, req.question)
    except Exception as e:
        raise HTTPException(502, f"그래프 추출 실패: {e}")
    log(f"그래프: 개체 {len(world.graph['entities'])}개, 관계 {len(world.graph['relations'])}개")
    return world.graph


@app.post("/api/agents")
async def api_agents(req: AgentsReq):
    _busy()
    if not world.question:
        raise HTTPException(400, "먼저 시드를 넣고 그래프를 만드세요")
    n = max(4, min(300, req.n))
    world.agents, world.posts, world.history, world.round, world.injections = [], [], [], 0, []
    log(f"페르소나 {n}명 생성 중 (배치 {math.ceil(n / 6)}개 동시 요청)…")
    world.agents = await make_personas(n)
    log(f"페르소나 {len(world.agents)}명 준비 완료")
    return {"agents": [a.public() for a in world.agents]}


@app.post("/api/simulate")
async def api_simulate(req: SimReq):
    _busy()
    if not world.agents:
        raise HTTPException(400, "먼저 에이전트를 만드세요")
    world.task = asyncio.create_task(run_simulation(max(1, min(50, req.rounds)), max(1, min(512, req.concurrency))))
    return {"ok": True}


@app.post("/api/stop")
async def api_stop():
    world.stop = True
    return {"ok": True}


@app.post("/api/inject")
async def api_inject(req: InjectReq):
    text = req.text.strip()[:300]
    if not text:
        raise HTTPException(400, "빈 변수")
    world.pending_news.append(text)
    world.injections.append({"round": world.round + 1, "text": text})
    log(f"신의 시점 변수 주입 → 다음 라운드(R{world.round + 1})에 반영: {text}")
    return {"ok": True, "round": world.round + 1}


@app.post("/api/report")
async def api_report():
    if not world.history:
        raise HTTPException(400, "시뮬레이션을 먼저 실행하세요")
    msgs = [{"role": "system", "content": REPORT_SYS}, {"role": "user", "content": REPORT_USER.format(ctx=report_context())}]

    async def gen():
        buf = []
        async for d in chat_stream(msgs, max_tokens=2200):
            buf.append(d)
            yield d
        world.report = "".join(buf)

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")


class ChatReq(BaseModel):
    message: str
    history: list[dict] = []


class SurveyReq(BaseModel):
    question: str
    concurrency: int = 64


@app.post("/api/report_chat")
async def api_report_chat(req: ChatReq):
    if not world.history:
        raise HTTPException(400, "시뮬레이션을 먼저 실행하세요")
    sys = (
        "너는 이 시뮬레이션 세계 전체를 기억하는 Report Agent 다. 아래 데이터와 리포트에 근거해 한국어로 간결하게(3~6문장) 답하고, "
        "가능하면 게시물을 > \"인용\" — @아이디 형식으로 근거로 든다. 데이터에 없는 건 모른다고 한다.\n\n"
        + report_context()
        + ("\n\n[작성된 리포트]\n" + world.report[:3000] if world.report else "")
    )
    msgs = [{"role": "system", "content": sys}] + [m for m in req.history[-8:] if m.get("role") in ("user", "assistant")] + [
        {"role": "user", "content": req.message}
    ]
    return StreamingResponse(chat_stream(msgs, max_tokens=600, temperature=0.5), media_type="text/plain; charset=utf-8")


SURVEY_USER = """[설문] {q}
너의 기억과 입장대로 솔직하게 답하라. 출력 JSON: {{"answer": "한두 문장 답변", "choice": "찬성|중립|반대"}}"""


@app.post("/api/survey")
async def api_survey(req: SurveyReq):
    """Ask every agent the same question at once — one concurrent burst, streamed back as NDJSON."""
    if not world.agents:
        raise HTTPException(400, "에이전트가 없습니다")
    q = req.question.strip()[:300]
    sem = asyncio.Semaphore(max(1, min(512, req.concurrency)))
    log(f"전체 설문 — 에이전트 {len(world.agents)}명에게 동시에 질문: {q}")

    async def ask(a: Agent) -> dict:
        async with sem:
            sys = ACT_SYS.format(
                name=a.name, handle=a.handle, age=a.age, occupation=a.occupation, bio=a.bio,
                entity=f"너는 '{a.entity}'을(를) 대표한다. " if a.entity else "",
                stance_word=stance_words(a.stance), openness_word=openness_words(a.openness),
            ) + "\n[기억]\n" + "\n".join(f"- {m}" for m in a.memory[-8:])
            try:
                out = await chat_json([{"role": "system", "content": sys}, {"role": "user", "content": SURVEY_USER.format(q=q)}], max_tokens=200)
            except Exception as e:
                out = {"answer": f"(응답 실패: {e})", "choice": "중립"}
            return {"agent": a.id, "answer": str(out.get("answer", ""))[:240], "choice": str(out.get("choice", "중립"))[:4]}

    async def gen():
        t = time.time()
        for coro in asyncio.as_completed([ask(a) for a in world.agents]):
            yield json.dumps(await coro, ensure_ascii=False) + "\n"
        log(f"설문 완료 — {len(world.agents)}명 응답, {time.time() - t:.1f}s")

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/interview")
async def api_interview(req: InterviewReq):
    if not (0 <= req.agent < len(world.agents)):
        raise HTTPException(404, "없는 에이전트")
    a = world.agents[req.agent]
    mine = [p for p in world.posts if p.author == a.id][-5:]
    sys = (
        f"너는 '{a.name}'(@{a.handle}), {a.age}세 {a.occupation}이다. {a.bio}\n"
        + (f"'{a.entity}'을(를) 대표한다.\n" if a.entity else "")
        + f"이슈: {world.question}\n현재 입장: {stance_label(a.stance)} ({a.stance:+.2f}), 시작 입장 {stance_label(a.stance0)} ({a.stance0:+.2f}).\n"
        + "[기억]\n" + "\n".join(f"- {m}" for m in a.memory[-15:])
        + "\n[내가 쓴 글]\n" + "\n".join(f"- {p.content}" for p in mine)
        + "\n인터뷰에 응하는 중이다. 이 사람의 말투와 입장, 기억을 유지하며 한국어로 3~5문장 답하라."
    )
    msgs = [{"role": "system", "content": sys}] + [m for m in req.history[-8:] if m.get("role") in ("user", "assistant")] + [
        {"role": "user", "content": req.message}
    ]
    return StreamingResponse(chat_stream(msgs, max_tokens=400, temperature=0.8), media_type="text/plain; charset=utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "7860")))
