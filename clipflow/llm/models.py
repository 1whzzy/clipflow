"""Model access. Nodes and agents never hold a model client; they ask for a tier.

One OpenAI-compatible endpoint (the company relay) serves every tier, so changing provider means
changing .env, not code. SDK retries are off (`max_retries=0`): retries happen in the agent loop,
where every attempt and its problems are recorded.
"""
import json
import statistics
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, Future, wait
from dataclasses import dataclass, field
from typing import Literal, Protocol

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from ..settings import Settings

Tier = Literal["reasoning", "creative", "fast", "routine", "vision", "check", "pick"]

# From the V2.0 tech plan, table 7. `vision` uses LLM_VISION_MODEL (a model that accepts images); `routine`
# (matching points, laying out shots: nothing a viewer hears or reads) LLM_ROUTINE_MODEL when one is set.
TIERS: dict[Tier, dict] = {
    "reasoning": {"temperature": 0.2, "timeout": 120},
    "creative": {"temperature": 0.6, "timeout": 120},
    "fast": {"temperature": 0.1, "timeout": 60},
    "routine": {"temperature": 0.2, "timeout": 120},
    "vision": {"temperature": 0.1, "timeout": 120},
    # the checks after the lines are chosen (compliance, captions, breaks, the final read, titles): LLM_CHECK_MODEL.
    # On the real calls of 2026-12-02 gpt-6.2-astra took 20-40 s each whatever its reasoning effort, gpt-6.2-sol at
    # effort low 8-17 s with the same findings (scratchpad bench, 红蔷迷梦)
    "check": {"temperature": 0.2, "timeout": 90},
    # cutting the passage, judging the versions, polishing and picking lines: LLM_PICK_MODEL. On gpt-6.2-sol at effort
    # low 红蔷迷梦 took 375 s and 一帘竹吟 234 s, against 565 s and 472 s on gpt-6.2-astra, with narrations as good
    # (2026-12-02). Finding the product (locate) stays on LLM_MODEL.
    "pick": {"temperature": 0.2, "timeout": 120},
}


@dataclass
class Reply:
    """What a model returned for one structured call: raw arguments (not yet validated) + usage."""

    args: dict
    model: str
    seconds: float
    tokens_in: int = 0
    tokens_out: int = 0


class StructuredModel(Protocol):
    name: str

    def call(self, messages: list[BaseMessage], schema: type[BaseModel]) -> Reply:
        """Ask the model to answer by filling `schema`. Returns the raw arguments; the caller validates."""
        ...


class ModelProvider(Protocol):
    def get(self, tier: Tier) -> StructuredModel: ...


# The relay answers most calls in 10-25 s and now and then sits on one for 60-120 s, whatever was asked
# (2026-12-01: one pick of a run took 101 s; a one-word question between 4 and 61 s). A call much slower than
# its kind usually is gets a twin; whichever answers first is used. About one call in eight.
TWIN_AFTER = 1.5  # times the usual time of this kind of call
TWIN_MIN_S = {"vision": 25.0}
TWIN_DEFAULT_S = 12.0  # never sooner than this
TWIN_UNKNOWN_S = 22.0  # before five calls of a kind are known
MAX_CALLS = 20  # at once, for every video being made in this process (the relay's rate limit)

_took: dict[str, deque] = defaultdict(lambda: deque(maxlen=40))  # kind of call → seconds, newest last
_slots = threading.BoundedSemaphore(MAX_CALLS)


def twin_after(kind: str, tier: str) -> float:
    known = _took[kind]
    usual = statistics.median(known) * TWIN_AFTER if len(known) >= 5 else TWIN_UNKNOWN_S
    return max(TWIN_MIN_S.get(tier, TWIN_DEFAULT_S), usual)


def _start(work) -> Future:
    """`work()` in a daemon thread: the loser of two is left to finish by itself and holds nothing up."""
    fut: Future = Future()

    def run():
        try:
            fut.set_result(work())
        except BaseException as e:  # noqa: BLE001
            fut.set_exception(e)

    threading.Thread(target=run, name="model-call", daemon=True).start()
    return fut


def first_answer(work, kind: str, tier: str):
    """`work()`, and a second one when the first is late. An error is final once nothing is left to wait for."""
    t0 = time.monotonic()
    with _slots:
        running = {_start(work)}
        late = twin_after(kind, tier)
        twinned = False
        while True:
            done, running = wait(running, None if twinned else max(0.0, late - (time.monotonic() - t0)),
                                 return_when=FIRST_COMPLETED)
            error = None
            for fut in done:
                error = fut.exception()
                if error is None:
                    _took[kind].append(time.monotonic() - t0)
                    return fut.result()
                if out_of_quota(error):
                    raise error
            if error is not None and not running:
                raise error
            if not done and not twinned:
                twinned = True
                if _slots.acquire(blocking=False):  # only with room to spare: a slow relay isn't asked twice as much
                    fut = _start(work)
                    fut.add_done_callback(lambda _: _slots.release())
                    running |= {fut}


_clients: dict = {}
_clients_lock = threading.Lock()


@dataclass
class ChatModel:
    """A LangChain ChatOpenAI pointed at the relay, forced to answer through one tool (= the schema)."""

    name: str
    tier: Tier
    settings: Settings = field(repr=False)
    effort: str = ""  # reasoning_effort for the relay ("low", "none", ...); empty: the model's own default

    def _client(self):
        from langchain_openai import ChatOpenAI  # imported here so tests and graph drawing need no endpoint

        cfg = TIERS[self.tier]
        key = (self.name, self.tier, self.effort, self.settings.llm_base_url, self.settings.llm_api_key)
        with _clients_lock:
            if key not in _clients:
                _clients[key] = ChatOpenAI(
                    model=self.name, base_url=f"{self.settings.llm_base_url}/v1", api_key=self.settings.llm_api_key,
                    temperature=cfg["temperature"], timeout=cfg["timeout"], max_retries=0,
                    **({"reasoning_effort": self.effort} if self.effort else {}),
                )
            return _clients[key]

    def call(self, messages: list[BaseMessage], schema: type[BaseModel]) -> Reply:
        # Function calling works on every model the relay offers (probe_models.py); json_schema mode does not.
        bound = self._client().bind_tools([schema], tool_choice=schema.__name__)
        t0 = time.monotonic()
        try:
            msg = first_answer(lambda: bound.invoke(messages), f"{self.name}:{schema.__name__}", self.tier)
        except Exception as e:  # noqa: BLE001
            if out_of_quota(e):
                raise QuotaExhausted(self.name) from e
            raise
        calls = getattr(msg, "tool_calls", None) or []
        args = calls[0]["args"] if calls else _json_or_empty(msg.content)
        usage = getattr(msg, "usage_metadata", None) or {}
        return Reply(args=args, model=self.name, seconds=time.monotonic() - t0,
                     tokens_in=usage.get("input_tokens", 0), tokens_out=usage.get("output_tokens", 0))


QUOTA_WORDS = ("额度不足", "余额不足", "预扣费额度失败", "剩余额度", "insufficient_quota", "insufficient quota",
               "quota exceeded")


class QuotaExhausted(RuntimeError):
    """The relay account has no credit left. Not retried: every call fails the same way until someone
    tops it up (2026-11-28: the relay answered 500 「用户额度不足」, retried three times per call, and the
    task failed with the message garbled)."""

    def __init__(self, model: str):
        super().__init__(f"模型中转账户额度不足（{model}）：请联系管理员充值后重试。")


def out_of_quota(e: BaseException) -> bool:
    text = " ".join(str(x) for x in (e, getattr(e, "message", ""), getattr(e, "body", "")) if x)
    return any(w in text.lower() for w in QUOTA_WORDS)


def relay_trouble(e: BaseException) -> tuple[float, str] | None:
    """(seconds to wait, reason) when `e` (or what caused it) means the model relay can't serve now,
    not that the task is wrong: out of credit (wait 30 min), unreachable, overloaded or failing (5 min).
    None for anything else. Platform workflows turn this into a deferral instead of a failure."""
    import openai

    seen, x = 0, e
    while x is not None and seen < 10:
        if isinstance(x, QuotaExhausted) or out_of_quota(x):
            return 1800, "模型中转账户额度不足，充值后自动继续"
        if isinstance(x, (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError,
                          TimeoutError, ConnectionError)):
            return 300, f"模型网关暂时不可用（{type(x).__name__}），稍后自动重试"
        status = getattr(x, "status_code", None)
        if isinstance(status, int) and (status >= 500 or status == 429):
            return 300, f"模型网关暂时不可用（{status}），稍后自动重试"
        x, seen = x.__cause__ or x.__context__, seen + 1
    return None


def _json_or_empty(content) -> dict:
    try:
        value = json.loads(content) if isinstance(content, str) else {}
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        return {}


@dataclass
class RelayModels:
    """The production provider: every tier on the relay from .env."""

    settings: Settings

    def get(self, tier: Tier) -> StructuredModel:
        if not self.settings.llm_base_url or not self.settings.llm_api_key:
            raise RuntimeError("LLM_BASE_URL / LLM_API_KEY missing from .env")
        name = {"vision": self.settings.llm_vision_model, "routine": self.settings.llm_routine_model,
                "check": self.settings.llm_check_model, "pick": self.settings.llm_pick_model}.get(tier) or self.settings.llm_model
        effort = {"check": self.settings.llm_check_effort, "routine": self.settings.llm_check_effort,
                  "pick": self.settings.llm_pick_effort}.get(tier, "")
        return ChatModel(name=name, tier=tier, settings=self.settings, effort=effort)
