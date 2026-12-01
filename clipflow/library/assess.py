"""Each sentence judged twice, separately: can the anchor's words be used, and can the picture be shown.
Then what generation may do with it. Local only: the editing rules in config.yaml, the audio, OpenCV.

    voice    good    clean speech that stands on its own
             usable  usable with care: a filler word, a dangling 「而且」 at the start, fast or slow speech,
                     「你看」 that needs the picture
             poor    don't use: half a sentence, price or link talk, live-room talk, a banned word, a
                     complaint, too short, too quiet
    picture  good / ok / bad / unknown (set at filing from the vision tags, migration 005), and why not
    usage    as_is       her words over her picture
             voice_only  her words over other footage (the picture can't be shown, or she leaves it)
             skip        don't use

The same rules the quote picker checks (agents/script.py), so the library and the picker agree on what
is usable. ASSESSED is the version of these rules: a backfill redoes sentences assessed with an older one.
"""
import re

from ..rules import PRICE

ASSESSED = 3  # 2: a short line (0.8-1.2 s) is usable with care; 3: pauses before / after (voice model)

# shorter than MIN_MS sounds cut off on its own but works joined with its neighbour (「我穿的是黑色啊」);
# shorter than TOO_SHORT_MS is a fragment; longer than MAX_MS rambles (the picker allows 8 s a quote)
TOO_SHORT_MS, MIN_MS, MAX_MS = 800, 1200, 15000
FAST, SLOW = 8.0, 2.5  # characters per second of speech
QUIET_DB = -38.0
PAUSE_MS = 90  # a pause at least this long before / after a sentence: it can be cut out cleanly  # RMS of the sentence: below this the anchor is off mic or drowned out
AWAY_MS = 1250  # nobody in the picture this long: voice only (workers.pilot.ABSENT_MS)

POOR = {"incomplete", "too_short", "price", "live_room", "banned_word", "undercut", "quiet", "list_marker"}
LABELS = {  # for people: the workbench and the search command show these
    "incomplete": "半句话", "too_short": "太短", "short": "偏短（宜连着前后句用）", "too_long": "太长", "price": "说价格", "live_room": "直播间用语",
    "banned_word": "极限词", "undercut": "说缺点", "quiet": "声音太小", "list_marker": "带编号",
    "filler": "口头禅", "connective_start": "以连接词开头", "deictic": "要配画面", "fast": "语速太快",
    "slow": "语速太慢", "repeat": "重复", "runon_start": "开头连着上一句", "runon_end": "结尾连着下一句",
    "not_visible": "看不到商品", "other_item": "画面是别的款", "distraction": "画面有干扰", "away": "主播离开画面",
    "unknown_picture": "画面未判断",
}

_PUNCT = re.compile(r"[\s，。！？、,.!?；;：:“”\"'…~～]")


def voice_issues(text: str, start_ms: int, end_ms: int, complete: bool, words: list[dict] | None,
                 rules, loudness_db: float | None = None, pauses: tuple[int, int] | None = None) -> list[dict]:
    """[{code, detail}] for the anchor's words on their own."""
    out = []

    def add(code, detail=""):
        out.append({"code": code, "detail": detail})

    bare = _PUNCT.sub("", text)
    rate = speech_rate(text, words, start_ms, end_ms)
    if not complete:
        add("incomplete")
    if end_ms - start_ms < TOO_SHORT_MS:
        add("too_short", f"{(end_ms - start_ms) / 1000:.1f}s")
    elif end_ms - start_ms < MIN_MS:
        add("short", f"{(end_ms - start_ms) / 1000:.1f}s")
    elif end_ms - start_ms > MAX_MS:
        add("too_long", f"{(end_ms - start_ms) / 1000:.1f}s")
    if m := PRICE.search(text):
        add("price", m.group(0))
    for code, words_list in (("live_room", rules.live_room_phrases), ("undercut", rules.undercuts),
                             ("list_marker", rules.list_markers), ("filler", rules.hesitations),
                             ("deictic", rules.deictic)):
        if hit := next((w for w in words_list if w in text), None):
            add(code, hit)
    checked = text
    for ok in rules.banned_word_exceptions:
        checked = checked.replace(ok, "")
    if hit := next((w for w in rules.banned_words if w in checked), None):
        add("banned_word", hit)
    if hit := next((c for c in rules.opening_connectives if text.startswith(c)), None):
        add("connective_start", hit)
    if rate:
        if rate > FAST:
            add("fast", f"{rate:.1f}字/秒")
        elif rate < SLOW and len(bare) >= 6:
            add("slow", f"{rate:.1f}字/秒")
    if loudness_db is not None and loudness_db < QUIET_DB:
        add("quiet", f"{loudness_db:.0f} dB")
    if rep := _repeat(text):
        add("repeat", rep)
    if pauses is not None:  # she runs straight on: cut out here, it starts / ends mid-sound
        if pauses[0] < PAUSE_MS:
            add("runon_start")
        if pauses[1] < PAUSE_MS:
            add("runon_end")
    return out


def voice_of(issues: list[dict]) -> str:
    codes = {i["code"] for i in issues}
    if codes & POOR:
        return "poor"
    return "usable" if codes else "good"


def picture_issues(picture: str, note: str, away: list[tuple[int, int]], distractions: list[str]) -> list[dict]:
    """[{code, detail}] for what is on screen. `note` is the vision tags' note from filing; `away` the
    stretches OpenCV found nobody in the picture."""
    out = []
    if away:
        out.append({"code": "away", "detail": f"{sum(b - a for a, b in away) / 1000:.1f}s"})
    if picture == "unknown":
        out.append({"code": "unknown_picture", "detail": ""})
    elif picture == "bad":
        if hit := next((d for d in distractions if d in note), None):
            out.append({"code": "distraction", "detail": hit})
        elif any(w in note for w in ("别的款", "其他商品", "另一件", "不是这件")):
            out.append({"code": "other_item", "detail": note[:40]})
        elif any(w in note for w in ("空镜", "未见人物", "无人")) and not away:
            out.append({"code": "away", "detail": note[:40]})
        else:
            out.append({"code": "not_visible", "detail": note[:40]})
    return out


def usage_of(voice: str, picture: str, picture_problems: list[dict]) -> str:
    if voice == "poor":
        return "skip"
    if picture in ("good", "ok") and not any(i["code"] == "away" for i in picture_problems):
        return "as_is"
    return "voice_only"


def speech_duration(words: list[dict] | None, start_ms: int, end_ms: int) -> int:
    """Milliseconds actually spoken: the words' own spans when known (pauses left out), else the sentence."""
    spans = [(w["start_ms"], w["end_ms"]) for w in words or [] if "start_ms" in w and "end_ms" in w]
    total = sum(max(0, b - a) for a, b in spans)
    return total or max(0, end_ms - start_ms)


def speech_rate(text: str, words: list[dict] | None, start_ms: int, end_ms: int) -> float | None:
    """Characters per second of speech. The words' own spans only when they cover the sentence (a partial
    list would inflate the rate); else the sentence's span."""
    bare = _PUNCT.sub("", text)
    covered = sum(len(_PUNCT.sub("", w.get("w", ""))) for w in words or [])
    ms = speech_duration(words if bare and covered >= 0.8 * len(bare) else None, start_ms, end_ms)
    return round(len(bare) * 1000 / ms, 2) if ms and bare else None


def _repeat(text: str) -> str:
    """A clause said twice in a row (「上班必备，上班必备」)."""
    parts = [p for p in re.split(r"[，,。！？!?]", text) if len(_PUNCT.sub("", p)) >= 3]
    for a, b in zip(parts, parts[1:], strict=False):
        if _PUNCT.sub("", a) == _PUNCT.sub("", b):
            return _PUNCT.sub("", a)
    return ""


def label(issues: list[dict]) -> str:
    return "、".join(LABELS.get(i["code"], i["code"]) + (f"（{i['detail']}）" if i.get("detail") else "")
                    for i in issues)
