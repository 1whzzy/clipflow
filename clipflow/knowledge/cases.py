"""The team's two reference libraries (Feishu exports) → rows of the `cases` table.

    爆款拆解素材库 (带货剪辑组长爆款拆解素材库.xlsx, sheet 数据表): a team lead's breakdown of a top video:
        category, scene, pain point, hook type and hook copy, selling points, script, GMV, link
    优秀切片文案库 (7. 优秀切片文案库.xlsx, sheet 1.文案库): top slices' first five seconds:
        product, IP, category, GMV, publish date, opening copy and its type, number of shots

Cleaning: the template row ("举例：…") and rows without any copy are dropped, "视频丢失" is not copy,
HYPERLINK formulas become plain URLs, GMV "120,775" becomes a number, hook types are normalized
("实用性总结开头" and "实用性总结" are one type). Who recorded a row is not kept.
"""
import re
from datetime import datetime
from pathlib import Path

LOST = {"视频丢失", "无", "-", "—"}


def norm_hook(raw: str) -> str:
    """情绪开头 → 情绪；卖点开头  (颜色） → 卖点（颜色）；实用性总结开头 → 实用性总结."""
    s = re.sub(r"\s+", "", raw or "").replace("(", "（").replace(")", "）")
    s = s.replace("开头", "")
    s = {"情绪共鸣": "情绪", "痛点开头": "痛点"}.get(s, s)
    return s


def category_of(product_category: str, known: set[str]) -> str:
    """Our product sheet's category (休闲裤) → the libraries' category (裤子)."""
    c = (product_category or "").strip()
    if c in known:
        return c
    # 2026-12-04: 毛呢大衣 (人间晚秋) and 鹅绒服 (寒屿清川) found no category and got no reference openings at all
    for suffix, group in (("裤", "裤子"), ("半身裙", "半身裙"), ("连衣裙", "连衣裙"), ("裙", "半身裙"),
                          ("衬衫", "衬衫"), ("西装", "西装"), ("外套", "外套"), ("大衣", "外套"), ("绒服", "外套"),
                          ("风衣", "外套"), ("夹克", "外套"), ("针织", "针织衫"), ("毛衣", "针织衫"), ("开衫", "针织衫"),
                          ("打底", "针织衫"), ("T恤", "T恤"), ("卫衣", "T恤"), ("马甲", "马甲")):
        if suffix in c and group in known:
            return group
    return c


def _url(v) -> str:
    s = str(v or "").strip()
    m = re.search(r'HYPERLINK\(\s*"([^"]+)"', s)
    return m.group(1) if m else s if s.startswith("http") else ""


def _num(v) -> float | None:
    try:
        return float(str(v).replace(",", "").replace("，", "").strip())
    except (TypeError, ValueError):
        return None


def _text(v) -> str:
    s = str(v or "").strip()
    return "" if s in LOST else s


def _date(v):
    if isinstance(v, datetime):
        return v
    try:
        return datetime.fromisoformat(str(v).strip()) if v else None
    except ValueError:
        return None


def _rows(path: Path, sheet: str) -> list[dict]:
    import openpyxl

    wb = openpyxl.load_workbook(path)  # not read-only: these exports report a wrong sheet size
    ws = wb[sheet]
    rows = list(ws.iter_rows())
    head = [str(c.value or "").strip() for c in rows[0]]
    out = []
    for n, r in enumerate(rows[1:], 2):
        rec = {"_row": n}
        for h, c in zip(head, r, strict=False):
            v = c.value
            if c.hyperlink is not None and c.hyperlink.target:
                v = c.hyperlink.target
            rec[h] = v
        out.append(rec)
    return out


def breakdown(path: Path) -> list[dict]:
    out = []
    for r in _rows(path, "数据表"):
        product = _text(r.get("产品"))
        hook, script, copy = _text(r.get("钩子文案")), _text(r.get("脚本文案")), _text(r.get("文案"))
        if product.startswith("举例") or not (hook or script or copy):
            continue
        points = [p for p in (_text(r.get("一级卖点")), _text(r.get("二级卖点"))) if p]
        out.append({
            "id": f"breakdown:{r.get('编码') or r['_row']}", "source": "breakdown", "product": product,
            "category": _text(r.get("类目")), "hook_type_raw": _text(r.get("钩子类型")),
            "hook_text": hook or copy[:120], "script": script or copy, "selling_points": points,
            "scene": _text(r.get("场景")), "pain_point": _text(r.get("痛点")), "anchor": "",
            "gmv": _num(r.get("GMV")), "published_at": None, "url": _url(r.get("视频链接")), "shots": None})
    return _finish(out)


def copy_library(path: Path) -> list[dict]:
    out = []
    for r in _rows(path, "1.文案库"):
        opening = _text(r.get("前五秒文案"))
        if not opening:
            continue
        shots = _num(r.get("画面数量"))
        out.append({
            "id": f"copy_library:{r['_row']}", "source": "copy_library", "product": _text(r.get("产品名称")),
            "category": _text(r.get("产品类型")), "hook_type_raw": _text(r.get("文案类型")), "hook_text": opening,
            "script": "", "selling_points": [], "scene": "", "pain_point": "", "anchor": _text(r.get("IP")),
            "gmv": _num(r.get("成交金额")), "published_at": _date(r.get("发布日期")), "url": _url(r.get("视频链接")),
            "shots": int(shots) if shots else None})
    return _finish(out)


def _finish(rows: list[dict]) -> list[dict]:
    for r in rows:
        r["hook_type"] = norm_hook(r["hook_type_raw"])
        parts = [r["hook_text"], "；".join(r["selling_points"]), r["pain_point"], r["scene"],
                 r["script"][:400] if r["script"] != r["hook_text"] else ""]
        r["body"] = "\n".join(p for p in parts if p)
    return rows


def load_all(root: Path) -> list[dict]:
    """Both libraries from the project folder; a missing file is skipped."""
    rows = []
    for name, fn in (("带货剪辑组长爆款拆解素材库.xlsx", breakdown), ("7. 优秀切片文案库.xlsx", copy_library)):
        if (root / name).is_file():
            rows += fn(root / name)
    return rows
