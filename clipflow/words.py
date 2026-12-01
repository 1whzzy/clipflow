"""Which characters belong together: no cut, caption break or picture change may come between them.

2026-12-01 review: 「这里做了一 | 点捏褶」, after several complaints of the same kind. Lists of words to keep together
never end, so the anchors' own words are counted: in all transcripts of the shop's replays (530,000 characters),
how much oftener two characters stand side by side than chance would have it (捏褶 12.2, 特别 8.9, 一点 4.1;
毛衣|它 −0.1, 服|这 −2.2). Pairs above a level are one word or one phrase.

    python -m clipflow.words        count again (after many new replays) → clipflow/data/pairs.json
"""
import json
import math
import re
from collections import Counter
from functools import cache
from pathlib import Path

DATA = Path(__file__).with_name("data") / "pairs.json"
TOGETHER = 2.6  # log2 of how much oftener than chance
SEEN = 3  # times at least; a pair seen less often counts only when it is much oftener than chance
RARE = 6.0
# Meant to stand apart whatever the count says: the second starts a new clause.
STARTERS = ("然后", "但是", "所以", "因为", "而且", "如果", "不过", "包括", "或者", "其实", "就是", "你看", "我们", "你们", "大家", "今年", "今天", "非常", "特别",
            "全都", "是不是", "去配", "去搭", "去穿", "去选", "再加", "这个", "连帽", "版型")
CJK = re.compile(r"[一-鿿]")


def count(texts) -> dict[str, float]:
    """{pair: score} of the pairs worth knowing."""
    one, two, n = Counter(), Counter(), 0
    for text in texts:
        for part in re.split(r"[^一-鿿]+", text):
            one.update(part)
            two.update(part[i:i + 2] for i in range(len(part) - 1))
            n += len(part)
    out = {}
    for pair, k in two.items():
        score = math.log2(k * n / (one[pair[0]] * one[pair[1]]))
        if score >= (TOGETHER if k >= SEEN else RARE):
            out[pair] = round(score, 1)
    return out


@cache
def pairs() -> dict[str, float]:
    return json.loads(DATA.read_text(encoding="utf-8")) if DATA.exists() else {}


def one_word(a: str, b: str) -> bool:
    """Does a break between these two texts (no punctuation in them) fall inside a word or a set phrase?"""
    if not a or not b or b.startswith(STARTERS):
        return False
    x, y = a[-1], b[0]
    if x.isascii() and y.isascii() and x.isalnum() and y.isalnum():  # a number, an English word
        return True
    if x.isdigit() and y in "%％斤码块元克米号度年月天个件条岁多几":
        return True
    return x + y in pairs()


def cohesion(a: str, b: str) -> float:
    """How strongly the two sides of a break belong together; 0 when they don't."""
    return 0.0 if not a or not b or b.startswith(STARTERS) else pairs().get(a[-1] + b[0], 0.0)


def main() -> int:
    from .settings import ROOT

    texts = [s["text"] for f in sorted((ROOT / "pilot" / "work").glob("*/transcript.json"))
             for s in json.loads(f.read_text(encoding="utf-8"))["segments"]]
    found = count(texts)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(dict(sorted(found.items())), ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{sum(map(len, texts))} characters, {len(found)} pairs → {DATA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
