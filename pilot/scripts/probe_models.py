"""Try every model the gateway lists: one short Chinese prompt, then one tool call.

  python pilot/scripts/probe_models.py [model ...]

Uses the OpenAI-compatible Chat Completions API, which is what this gateway serves.
Reads LLM_BASE_URL / LLM_API_KEY from .env; never prints the key.
"""
import json
import sys
import time

from openai import OpenAI, APIStatusError, APIConnectionError

from check_llm import load_env, transcript_slice

TOOL = {
    "type": "function",
    "function": {
        "name": "submit_segments",
        "description": "Submit the chosen clip segments for the short selling video, in play order.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["segments"],
            "properties": {"segments": {"type": "array", "items": {
                "type": "object", "additionalProperties": False,
                "required": ["start", "end", "role", "hook", "reason"],
                "properties": {
                    "start": {"type": "number"}, "end": {"type": "number"},
                    "role": {"type": "string", "enum": ["opening", "middle", "ending"]},
                    "hook": {"type": "string"}, "reason": {"type": "string"}}}}},
        },
    },
}

PROMPT = ("下面是一场女装直播的转写片段（时间单位：秒）。主播在卖一条显瘦的裤子。"
          "请挑出 2–4 段做成 30–45 秒的带货短视频：第一段是开头钩子，最后一段是价格或下单号召。"
          "只用和这条裤子有关的句子，每段起止落在整句上。完成后调用 submit_segments 工具提交。\n\n")


def short(e):
    if isinstance(e, APIStatusError):
        try:
            return f"HTTP {e.status_code}: {e.response.json().get('error', {}).get('message', '')[:90]}"
        except Exception:
            return f"HTTP {e.status_code}"
    return f"{type(e).__name__}: {str(e)[:90]}"


def main():
    base, key, _ = load_env()
    client = OpenAI(base_url=f"{base}/v1", api_key=key, timeout=180, max_retries=0)
    models = sys.argv[1:] or [m.id for m in client.models.list().data]
    slice_text = transcript_slice()

    for model in models:
        print(f"== {model}")
        try:
            t = time.time()
            r = client.chat.completions.create(model=model, messages=[
                {"role": "user", "content": "用一句话介绍你自己，并说出你的模型名称。"}])
            print(f"  chat OK {time.time() - t:.1f}s: {r.choices[0].message.content.strip()[:100]}")
        except (APIStatusError, APIConnectionError) as e:
            print(f"  chat FAILED {short(e)}")
            continue
        try:
            t = time.time()
            r = client.chat.completions.create(model=model, tools=[TOOL], messages=[
                {"role": "user", "content": PROMPT + slice_text}])
            calls = r.choices[0].message.tool_calls or []
            if not calls:
                print(f"  tools: no tool call (finish={r.choices[0].finish_reason})")
                continue
            segs = json.loads(calls[0].function.arguments)["segments"]
            total = sum(s["end"] - s["start"] for s in segs)
            u = r.usage
            print(f"  tools OK {time.time() - t:.1f}s: {len(segs)} segments, {total:.0f}s, "
                  f"tokens {u.prompt_tokens}/{u.completion_tokens}")
            for s in segs:
                print(f"    {s['role']:8} {s['start']:6.1f}-{s['end']:6.1f} {s['hook'][:8]:8} {s['reason'][:50]}")
        except (APIStatusError, APIConnectionError) as e:
            print(f"  tools FAILED {short(e)}")
        except (KeyError, json.JSONDecodeError) as e:
            print(f"  tools: bad arguments ({e})")


if __name__ == "__main__":
    main()
