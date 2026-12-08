"""The narration as the shop's editors make it: one stretch of her talking, as she said it, with only whole
off-topic sentences taken out (their three published videos, 2026-12-02/03: 33-53 s, one take each).

Why this comes first (2026-12-03, all 14 products): every product with a real selling segment has a minute of replay
with 45-59 s of complete, usable sentences about it (the knowledge base's own labels), yet the videos came out
14-29 s. The model's cut lists stitched pieces (clauses 47, then 54-61, then 62-66); every seam is a cut that may
land inside a word, and each line the listening check found rough was cut again without that spot, up to four times,
until 55 s of 浪漫琦梦's best talk was 14 s. One stretch has two seams at most, and its sentences stay in her order:
it flows because she said it that way.

Pure: it reads the knowledge base's sentences (usage, complete, topic, picture) and where she pauses; no model.
"""
import re

from ..agents.cut import ANSWERS, dangling_end
from ..contracts import Quote, QuoteList
from ..rules import order_talk

CONT_GAP_MS = 2500  # silence longer than this between two sentences: not one stretch of talk
DETOUR_MS = 30_000  # talk about something else this long between two sentences: not one stretch either. 12 s ended
# 亦安时予's stretch at a 16 s chat with viewers, which an editor simply cuts out (2026-12-07); a skip is a seam (SEAM_COST_MS)
WEAK_OPENING_TOPICS = ("开场引入", "其他")  # 「我们来开始开里面的T吧」: not what a viewer stays for
STRONG_OPENING_TOPICS = ("上身效果", "版型", "颜色")  # what the editors' openings say first
QUESTION_END = re.compile(r"(吗|呢|不|没|对不对|是不是|好不好|有没有|行不行|可不可以|[?？])[\s,，。.!！~～啊呀]*$")
PICTURE_WEIGHT = {"good": 1.0, "ok": 0.85}  # anything else: her voice over other pictures
OPENING_BONUS_MS = 3000
SEAM_COST_MS = 2500  # a sentence taken out inside the stretch: a seam, which may sound
UNPAUSED_SEAM = 3  # a seam (or the end) where the pause data says she runs on counts this many: the listening check
# (free, on the GPU) hears whether it is clean before the review (a paid call) reads it
COVERED = 0.75  # of a sentence's time its clauses must cover (one cut off at a block's edge says half of it)
SLACK = 1.4  # a stretch runs this much past the longest video: the review takes sentences out (一帘竹吟's two
# stretches lost an opening, a stutter and an ending and fell short, 2026-12-03); `fit` brings it back
TAKES = 3  # stretches tried, best first, from different parts of the replay
# an opening that answers someone, promises something for later or asks: the knowledge base calls 「可以看一下打底衫吗,
# 可以,可以我一会给你单穿看一下」 usable, but no video opens on it (一帘竹吟, 2026-12-03)
CHATTY = re.compile(r"吗|[?？]|一会|待会|等会|等一下|给你看|你们看|看一下|^(可以|对|好|嗯|行|是的|来|你看)")


def kind_words(category: str) -> list[str]:
    """How she names this kind of piece (针织衫 → 针织, 衫, 毛衣 …): a good opening says what it is."""
    more = {"衫": ["毛衣", "打底", "针织"], "衣": ["毛衣", "打底", "外套"], "裤": ["裤"], "裙": ["裙"], "套": ["外套", "大衣"],
            "恤": ["打底", "T恤"], "服": ["羽绒服", "外套"]}  # a T-shirt sold as a base layer: 「它是一个盖住屁股的一个打底」 (红蔷迷梦)
    # 毛呢大衣 → 大衣, 鹅绒服 → 绒服: what she calls it (「这个大衣有两个非常两百分的穿法」, 人间晚秋, 2026-12-08)
    words = [category, category[:2], category[-2:] if len(category) > 2 else "", category[-1:],
             *more.get(category[-1:], [])]
    return [w for w in dict.fromkeys(words) if w]


NAMES_IT_MS = 8000  # an opening that names the piece or its colour: worth this much talk
# 2026-12-04, the three reference edits all open on the piece and one concrete point: 「这树莓粉的毛衣主打的就是一个颜色
# 超级好看」, 「这条裤子对于梨形身材巨友好」, 「马甲喜欢的一定要去拿」. 亦安时予 opened on
# 「上身穿起来以后非常非常的舒服」, which names nothing (its topic, 上身效果, was enough for the old rule).


OTHER_PIECES = "裤裙鞋靴袜包"


def names_it(text: str, product) -> bool:
    """Does the sentence say what the piece is (毛衣, 裤子, 马甲 …) or one of its colours?"""
    from ..edges import plain

    said, category = plain(text), getattr(product, "category", "") or ""
    colors = [c for col in (getattr(product, "colors", None) or [])
              for c in {col, col.removesuffix("色")} if len(c) >= 2]
    other = "".join(ch for ch in OTHER_PIECES if ch not in category)

    def named(w: str) -> bool:  # not as part of another piece: 「打底裤」 doesn't name a 打底 top (红蔷迷梦, 2026-12-04)
        return any(said[k + len(w):k + len(w) + 1] not in other or not other
                   for k in range(len(said)) if said.startswith(w, k))

    words = [*kind_words(category), *(getattr(product, "aliases", None) or [])]  # aliases: what she calls it on air
    return any(named(w) for w in words if len(w) >= 2) or any(c in said for c in colors)


def _clauses_of(row: dict, clauses: list) -> list[int]:
    return [c.i for c in clauses if row["start_ms"] - 150 <= (c.start_ms + c.end_ms) // 2 <= row["end_ms"] + 150]


def _bare(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def bad_ending(text: str, calls: list[str]) -> bool:
    """A question, a bare answer word or a call to the room: the editors never end there."""
    return bool(QUESTION_END.search(text) or _bare(text).endswith(ANSWERS) or dangling_end(text, calls))


def opens(s: dict, inp, calls: list[str], before: set | None, strict: bool = True) -> bool:
    """Can a video open on this sentence: a usable one that says what the piece is or its strongest point, not chat.
    Not `strict`: after the review refused the opening, the next sentence it found fine may open without naming the
    piece or starting at a measured pause (the listening check hears that cut); 一帘竹吟's stretches ran out of
    sentences that met every rule and were dropped (2026-12-03)."""
    kinds = kind_words(getattr(inp.product, "category", "") or "")
    plain = (s["usable"] and not any(s["text"].startswith(c) for c in inp.rules.opening_connectives)
             and not CHATTY.search(s["text"]) and not dangling_end(s["text"], calls))
    if not strict:
        return plain
    return (plain and s["topic"] not in WEAK_OPENING_TOPICS
            and (s["topic"] in STRONG_OPENING_TOPICS or any(w in s["text"] for w in kinds))
            and (before is None or s["ids"][0] in before))


def sentences(inp, rows: list[dict]) -> list[dict]:
    """Her filed sentences, in order, with their clauses: {ids, text, start, end, usable, topic, w}."""
    lines = sorted(inp.clauses, key=lambda c: c.start_ms)
    sents = []
    for r in sorted(rows, key=lambda r: r["start_ms"]):
        ids = _clauses_of(r, lines)
        if not ids:
            continue
        text = "".join(c.text for c in lines if c.i in ids)
        covered = sum(c.end_ms - c.start_ms for c in lines if c.i in ids) / max(1, r["end_ms"] - r["start_ms"])
        usable = (covered >= COVERED and r.get("usage") in ("as_is", "voice_only") and r.get("complete")
                  and not any(i in inp.risky for i in ids) and not order_talk(text, inp.rules.order_talk))
        sents.append({"ids": ids, "text": text, "start": r["start_ms"], "end": r["end_ms"], "usable": usable,
                      "topic": r.get("topic") or "", "w": PICTURE_WEIGHT.get(r.get("picture"), 0.6)})
    return sents


def takes(inp, rows: list[dict], clean, enough_ms: float, most_ms: float, calls: list[str],
          most: int = TAKES) -> list[list[dict]]:
    """Up to TAKES stretches (their sentences, in order), best first, each with at least `enough_ms` of her speech
    (at her own pace) and at most `most_ms`. [] when the replay has no such stretch. `as_quotes` makes a narration
    of one; `refine` applies the review's verdicts to it."""
    lines = sorted(inp.clauses, key=lambda c: c.start_ms)
    after, before = (set(clean[1]), set(clean[0])) if clean else (None, None)
    sents = sentences(inp, rows)

    def paused(prev, nxt) -> bool:  # she pauses on both sides of what is taken out
        return after is None or (prev["ids"][-1] in after and nxt["ids"][0] in before)

    def windows(named: bool) -> list:
        found = []
        for a in range(len(sents)):
            if not opens(sents[a], inp, calls, before):
                continue
            if named and not names_it(sents[a]["text"], inp.product):  # say what it is first (NAMES_IT_MS)
                continue
            kept, seams, cut_before = [sents[a]], 0, False
            for b in range(a + 1, len(sents)):
                s, prev = sents[b], sents[b - 1]
                if sum(k["end"] - k["start"] for k in kept) >= most_ms * SLACK:
                    break  # long enough, with room for what the review takes out
                # what she says between two filed sentences isn't about the product (the knowledge base kept
                # only those):
                # it goes like a sentence taken out; silence, or a long detour, ends the stretch
                between = [c for c in lines if prev["end"] - 100 <= c.start_ms and c.end_ms <= s["start"] + 100
                           and c.i not in prev["ids"] and c.i not in s["ids"]]
                spoken = sum(c.end_ms - c.start_ms for c in between)
                if s["start"] - prev["end"] - spoken > CONT_GAP_MS or spoken > DETOUR_MS:
                    break
                if between and s["usable"]:
                    seams += 1 if paused(kept[-1], s) else UNPAUSED_SEAM
                    cut_before = True
                if s["usable"]:
                    kept.append({**s, "seam": cut_before})
                    cut_before = False
                    continue
                # taken out: only where she pauses around it and something usable follows on
                nxt = next((x for x in sents[b + 1:] if x["usable"]), None)
                if nxt is None:
                    break
                seams += 1 if paused(kept[-1], nxt) else UNPAUSED_SEAM
                cut_before = True
            while len(kept) > 1 and bad_ending(kept[-1]["text"], calls):  # close on something that closes
                kept.pop()
            if after is not None and kept[-1]["ids"][-1] not in after:
                seams += UNPAUSED_SEAM - 1  # it ends where she runs on: the listening check decides
            ms = sum(k["end"] - k["start"] for k in kept)
            if ms < enough_ms:
                continue
            score = (sum((k["end"] - k["start"]) * k["w"] for k in kept) - seams * SEAM_COST_MS
                     + (OPENING_BONUS_MS if kept[0]["topic"] in STRONG_OPENING_TOPICS else 0)
                     + (NAMES_IT_MS if names_it(kept[0]["text"], inp.product) else 0))
            found.append((score, kept))
        return found

    # the stretches that open on the piece's name first, best first; then the others, so a refused one still leaves
    # TAKES to try (亦安时予 had one named stretch, it was refused, and the cut lists made a worse video, 2026-12-04)
    out: list[list[dict]] = []
    for found in (windows(True), windows(False)):
        for _, kept in sorted(found, key=lambda f: -f[0]):
            if len(out) < most and all(kept[-1]["end"] < o[0]["start"] or kept[0]["start"] > o[-1]["end"] for o in out):
                out.append(kept)
    return out


# The editors' order (2026-12-04, the three reference edits): what it is and how it looks on, then why, the fabric, a
# detail, and how to wear it to close. Her livestream order wanders (a styling tip, then the fabric, then the look);
# a take is rearranged into this order, unit by unit, where she pauses between units.
ARC = {"开场引入": 0, "上身效果": 1, "颜色": 1, "版型": 2, "痛点": 2, "面料": 3, "做工细节": 4, "尺码": 5, "其他": 5,
       "搭配场景": 6}
MOST_MOVED = 3  # units moved at most: each move is a join of two moments; more sound pieced together


def units(inp, kept: list[dict], clean) -> list[list[dict]]:
    """The take in units that can't be separated: a sentence that goes on from the one before (a connective: 「所以」
    needs its reason) or follows it without a pause (no clean cut between them) stays with it."""
    after, before = (set(clean[1]), set(clean[0])) if clean else (None, None)
    out: list[list[dict]] = []
    for s in kept:
        joined = bool(out) and (
            any(s["text"].startswith(c) for c in inp.rules.opening_connectives)
            or (after is not None and not (out[-1][-1]["ids"][-1] in after and s["ids"][0] in before)))
        if joined and not s.get("seam"):
            out[-1].append(s)
        else:
            out.append([s])
    return out


def arrange(inp, kept: list[dict], clean, calls: list[str]) -> tuple[list[dict], int]:
    """(the take in the editors' order, how many units moved). The opening unit stays first; the others go by ARC
    (her order among equals); a unit that can't close isn't put last. Every unit that no longer follows its own
    predecessor starts at a seam (a cut, listened to like any other). Unchanged when more than MOST_MOVED would move."""
    parts = units(inp, kept, clean)
    if len(parts) < 3:
        return kept, 0
    head, rest = parts[0], parts[1:]

    def rank(u):
        topics = [s["topic"] for s in u]
        return min(ARC.get(t, 5) for t in topics)

    order = sorted(range(len(rest)), key=lambda k: (rank(rest[k]), k))
    if bad_ending(rest[order[-1]][-1]["text"], calls):  # close on the last unit that can close
        closing = next((k for k in reversed(order) if not bad_ending(rest[k][-1]["text"], calls)), None)
        if closing is not None:
            order.remove(closing)
            order.append(closing)
    moved = sum(1 for n, k in enumerate(order) if k != n)
    if moved > MOST_MOVED:  # too much to move: only her best close goes last (寒屿清川's 「看似基础，但实则实穿度很高」
        # was in the middle of its stretch, 2026-12-04)
        closes = [k for k in range(len(rest) - 1) if rank(rest[k]) == ARC["搭配场景"]
                  and not bad_ending(rest[k][-1]["text"], calls)]
        order = [k for k in range(len(rest)) if k != closes[-1]] + closes[-1:] if closes else list(range(len(rest)))
        moved = 1 if closes else 0
    if not moved:
        return kept, 0
    out, prev = list(head), -1
    for n, k in enumerate(order):
        u = rest[k]
        last = {"close": True} if n == len(order) - 1 else {}
        out += [dict(u[0], seam=u[0].get("seam") or k != prev + 1, **last), *(dict(x, **last) for x in u[1:])]
        prev = k
    return out, moved


def as_quotes(inp, kept: list[dict]) -> QuoteList:
    """One quote per run of sentences between the ones taken out (a seam starts the next)."""
    runs: list[list[dict]] = []
    for s in kept:
        if runs and not s.get("seam"):
            runs[-1].append(s)
        else:
            runs.append([s])
    by_i = {c.i: c for c in inp.clauses}
    quotes = []
    for n, run in enumerate(runs, 1):
        ids = [i for s in run for i in s["ids"]]
        ids = list(range(ids[0], ids[-1] + 1))  # whole clauses, in her order
        quotes.append(Quote(seq=n, asset_id=inp.asset_id, line_ids=ids, text="".join(by_i[i].text for i in ids),
                            role="opening" if n == 1 else "ending" if n == len(runs) else "middle",
                            point=run[0]["topic"] or "卖点", reason="一段连着讲的原话"))
    if len(quotes) == 1:  # one run: it opens and ends
        quotes[0] = quotes[0].model_copy(update={"role": "opening"})
    return QuoteList(product=inp.product.name, quotes=quotes, polished=True)


def refine(inp, kept: list[dict], wrong: set[int], clean, calls: list[str], enough_ms: float) -> list[dict] | None:
    """The stretch without the sentences the review refused (`wrong`: their positions in `kept`), or None when that
    can't be done cleanly: a sentence inside is taken out only where she pauses on both sides; the opening moves on to
    the next sentence that can open; the ending moves back to one that closes. Never shorter than `enough_ms`."""
    after, before = (set(clean[1]), set(clean[0])) if clean else (None, None)
    rows = [dict(s, bad=k in wrong) for k, s in enumerate(kept)]
    while rows and (rows[0]["bad"] or not opens(rows[0], inp, calls, before, strict=False)):
        rows.pop(0)
    if rows:
        rows[0] = dict(rows[0], seam=False)
    while rows and (rows[-1]["bad"] or bad_ending(rows[-1]["text"], calls)):
        rows.pop()
    out: list[dict] = []
    for k, r in enumerate(rows):
        if not r["bad"]:
            out.append(r)
            continue
        nxt = next((x for x in rows[k + 1:] if not x["bad"]), None)
        if not out or nxt is None:
            return None
        nxt["seam"] = True
    if not out or sum(r["end"] - r["start"] for r in out) < enough_ms:
        return None
    return out


def fit(kept: list[dict], enough_ms: float, most_ms: float, calls: list[str]) -> list[dict] | None:
    """The stretch cut back from its end to at most `most_ms`, ending on a sentence that closes; None if that leaves
    less than `enough_ms`."""
    out = list(kept)

    def ms():
        return sum(s["end"] - s["start"] for s in out)

    while len(out) > 1 and (ms() > most_ms or bad_ending(out[-1]["text"], calls)):
        if out[-1].get("close") and not bad_ending(out[-1]["text"], calls) and len(out) > 2                 and not out[-2].get("close"):  # the close arrange put last stays; what comes before it goes
            out.pop(-2)
            out[-1] = dict(out[-1], seam=True)
            continue
        out.pop()
    return out if ms() >= enough_ms and not bad_ending(out[-1]["text"], calls) else None
