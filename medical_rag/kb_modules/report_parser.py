"""
体检报告解析模块（Batch B）：PDF 文本抽取（PyMuPDF，文本型 PDF）+ 检验条目解析 + 异常标记。

设计要点：
- 解析与标记全部为确定性规则（规则库 reports/ref_ranges.json），不依赖 LLM；
- 异常判定优先使用报告自身打印的参考范围，规则库范围仅兜底；
- 未解析出的内容保留原文，由上层决策循环兜底；
- PyMuPDF 只能抽取文本型 PDF（扫描件是图片，抽不到文本，由上层提示暂不支持）。
"""

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

REF_RANGES_PATH = Path(__file__).resolve().parent.parent / "reports" / "ref_ranges.json"

FLAG_HIGH = "high"
FLAG_LOW = "low"
FLAG_NORMAL = "normal"
FLAG_POSITIVE = "positive"
FLAG_NEGATIVE = "negative"
FLAG_UNKNOWN = "unknown"

FLAG_CN = {
    FLAG_HIGH: "偏高", FLAG_LOW: "偏低", FLAG_NORMAL: "正常",
    FLAG_POSITIVE: "阳性", FLAG_NEGATIVE: "阴性", FLAG_UNKNOWN: "待确认",
}

_NUM = r"\d+(?:\.\d+)?"
_RANGE_RE = re.compile(rf"({_NUM})\s*(?:-|~|～|—|–|至|－)\s*({_NUM})")
# 单位里夹数字的干扰项：血常规计数单位 10^9/L、10^12/L 等，数值提取前剔除
_UNIT_NOISE_RE = re.compile(r"10\s*[\^×\*xX]?\s*\d{1,2}\s*/\s*[Ll]")
_LATIN_ALIAS_RE = re.compile(r"[A-Za-z0-9%+\-/\s]+")


def extract_pdf_text(file_bytes: bytes) -> str:
    """PDF → 文本。依赖 PyMuPDF（延迟导入，规则层与评测不加载）。"""
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise RuntimeError("缺少 pymupdf 依赖：pip install pymupdf") from e
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as e:
        raise ValueError(f"PDF 打开失败: {e}") from e
    try:
        pages = [page.get_text("text") for page in doc]
    finally:
        doc.close()
    return "\n".join(pages)


@lru_cache(maxsize=1)
def load_ref_ranges() -> tuple:
    """规则库条目（元组缓存，避免每次解析重读 JSON）。"""
    with open(REF_RANGES_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return tuple(data.get("items", []))


def _alias_pos(line: str, alias: str) -> Optional[int]:
    """别名定位：纯拉丁别名加词边界（防 "K" 误命中 "CK"），中文别名按子串。"""
    if _LATIN_ALIAS_RE.fullmatch(alias):
        m = re.search(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", line, re.IGNORECASE)
        return m.start() if m else None
    idx = line.find(alias)
    return idx if idx >= 0 else None


def _find_item(line: str, items: List[dict]):
    """最长别名命中优先，避免"血红蛋白"误吞"平均血红蛋白浓度"等前缀冲突。"""
    best, best_len = None, 0
    for it in items:
        for alias in it["aliases"]:
            pos = _alias_pos(line, alias)
            if pos is not None and len(alias) > best_len:
                best, best_len = (it, pos, alias), len(alias)
    return best


def _parse_value_ref(after: str):
    """条目名之后的片段里定位 结果值 与 参考范围：先找范围、再向前取最近数值；
    无范围时取第一个数值。返回 (value, ref)，均可为 None。"""
    seg = _UNIT_NOISE_RE.sub(" ", after)
    m = _RANGE_RE.search(seg)
    if m:
        ref = f"{m.group(1)}-{m.group(2)}"
        nums = re.findall(_NUM, seg[: m.start()])
        return (nums[-1] if nums else None), ref
    nums = re.findall(_NUM, seg)
    return (nums[0] if nums else None), None


def _default_ref(it: dict) -> str:
    low, high = it.get("low"), it.get("high")
    if low is not None and high is not None:
        return f"{low}-{high}"
    if high is not None:
        return f"≤{high}"
    if low is not None:
        return f"≥{low}"
    return ""


def _flag(it: dict, value: Optional[str], ref: Optional[str], line: str) -> str:
    """异常标记：定性型看阴阳性关键词；数值型与参考范围比较（报告范围优先，规则库兜底）。"""
    if it.get("type") == "qualitative":
        for t in it.get("positive_terms") or []:
            if t in line:
                return FLAG_POSITIVE
        for t in it.get("negative_terms") or []:
            if t in line:
                return FLAG_NEGATIVE
        return FLAG_UNKNOWN
    v = float(value) if value is not None else None
    lo, hi = it.get("low"), it.get("high")
    if ref:
        m = _RANGE_RE.fullmatch(ref)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
    if v is None:
        # 无数值但有箭头/升高降低字样时，按箭头标记
        if "↑" in line or "升高" in line or "增高" in line:
            return FLAG_HIGH
        if "↓" in line or "降低" in line or "减低" in line:
            return FLAG_LOW
        return FLAG_UNKNOWN
    if lo is not None and v < lo:
        return FLAG_LOW
    if hi is not None and v > hi:
        return FLAG_HIGH
    if lo is not None or hi is not None:
        return FLAG_NORMAL
    return FLAG_UNKNOWN


def parse_items(text: str) -> dict:
    """报告文本 → {"items": [{name, value, unit, ref, flag}, ...]}。

    name 为规则库归一化项目名；value/ref 优先取自报告原文；
    同一项目在报告中重复出现时只取首个（分组复测场景）。"""
    items = list(load_ref_ranges())
    parsed, seen = [], set()
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if len(line) < 2 or len(line) > 200:
            continue
        hit = _find_item(line, items)
        if hit is None:
            continue
        it, pos, alias = hit
        norm = it["name"]
        if norm in seen:
            continue
        seen.add(norm)
        after = line[pos + len(alias):]
        value, ref = _parse_value_ref(after)
        flag = _flag(it, value, ref, line)
        if it.get("type") == "qualitative":
            term = next((t for t in (it.get("positive_terms") or []) + (it.get("negative_terms") or [])
                         if t in line), "")
            value = term or value
        parsed.append({
            "name": norm,
            "value": value or "",
            "unit": it.get("unit", ""),
            "ref": ref or _default_ref(it),
            "flag": flag,
        })
    return {"items": parsed, "line_count": len((text or "").splitlines())}
