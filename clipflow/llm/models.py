"""Model access. Nodes and agents never hold a model client; they ask for a tier.

One OpenAI-compatible endpoint (the company relay) serves every tier, so changing provider means
changing .env, not code. SDK retries are off (`max_retries=0`): retries happen in the agent loop,
where every attempt and its problems are recorded.
"""
import json
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

from langchain_core.messages import BaseMessage
from pydantic import BaseModel

from ..settings import Settings

Tier = Literal["reasoning", "creative", "fast", "vision"]

# From the V2.0 tech plan, table 7. `vision` uses LLM_VISION_MODEL (a model that accepts images).
TIERS: dict[Tier, dict] = {
    "reasoning": {"temperature": 0.2, "timeout": 120},
    "creative": {"temperature": 0.6, "timeout": 120},
    "fast": {"temperature": 0.1, "timeout": 60},
    "vision": {"temperature": 0.1, "timeout": 120},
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


@dataclass
class ChatModel:
    """A LangChain ChatOpenAI pointed at the relay, forced to answer through one tool (= the schema)."""

    name: str
    tier: Tier
    settings: Settings = field(repr=False)

    def call(self, messages: list[BaseMessage], schema: type[BaseModel]) -> Reply:
        from langchain_openai import ChatOpenAI  # imported here so tests and graph drawing need no endpoint

        cfg = TIERS[self.tier]
        llm = ChatOpenAI(
            model=self.name, base_url=f"{self.settings.llm_base_url}/v1", api_key=self.settings.llm_api_key,
            temperature=cfg["temperature"], timeout=cfg["timeout"], max_retries=0,
        )
        # Function calling works on every model the relay offers (probe_models.py); json_schema mode does not.
        bound = llm.bind_tools([schema], tool_choice=schema.__name__)
        t0 = time.monotonic()
        try:
            msg = bound.invoke(messages)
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
        name = self.settings.llm_vision_model if tier == "vision" else self.settings.llm_model
        return ChatModel(name=name, tier=tier, settings=self.settings)
