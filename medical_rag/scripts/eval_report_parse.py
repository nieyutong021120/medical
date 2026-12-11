"""
体检报告解析层评测（Batch B）：程序生成多份模拟检验报告文本（覆盖多种排版形态），
校验 parse_items 的条目识别与异常标记。确定性评测：不调用 LLM、不依赖 langchain，
可在任意 Python 环境（含工作区）直接运行。

指标：
  识别率     = 解析出的真值条目数 / 生成条目总数
  标记准确率 = 标记正确的条目数 / 解析出的真值条目数
  误识别数   = 解析出但不在真值集里的条目数

build_report_case() 同时被 eval_report_e2e.py 复用，作为解读卡 e2e 评测的输入生成器。

运行：
  python -X utf8 medical_rag/scripts/eval_report_parse.py
  python -X utf8 medical_rag/scripts/eval_report_parse.py --cases 60
"""

import argparse
import importlib.util
import random
import sys
from pathlib import Path

RAG_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAG_DIR))

# 直接按文件路径加载 report_parser：kb_modules 包导入会连带加载 langchain 依赖，
# 使本确定性评测无法在无 langchain 的环境（如工作区）运行
def _load_report_parser():
    spec = importlib.util.spec_from_file_location(
        "report_parser", RAG_DIR / "kb_modules" / "report_parser.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


report_parser = _load_report_parser()
load_ref_ranges = report_parser.load_ref_ranges


def _fmt(v):
    return f"{v:g}"


def _sample_value(it, rng):
    """按规则库范围采样结果值，返回 (value, 真值标记)。

    只用单边范围（如 HDL ≥1.0）或下限为 0（如 CRP 0-8）的条目不生成
    不存在的异常方向：HDL 不生成"偏高"，CRP/DBIL/LDL 不生成"偏低"。"""
    lo, hi = it["low"], it["high"]
    modes = ["normal", "normal", "normal"]
    if hi is not None and hi > 0:
        modes += ["high", "high"]
    if lo is not None and lo > 0:
        modes += ["low"]
    if lo is None or lo <= 0:
        lo = hi * 0.3 if hi else 1.0
    if hi is None:
        hi = lo * 2.5
    mode = rng.choice(modes)
    if mode == "high":
        return round(rng.uniform(hi * 1.08, hi * 2.2), 3), "high"
    if mode == "low":
        return round(rng.uniform(lo * 0.35, lo * 0.92), 3), "low"
    margin = (hi - lo) * 0.25
    return round(rng.uniform(lo + margin, hi - margin), 3), "normal"


def _ref_str(it):
    lo, hi = it["low"], it["high"]
    if lo is not None and hi is not None:
        return f"{_fmt(lo)}-{_fmt(hi)}"
    if hi is not None:
        return f"≤{_fmt(hi)}"
    return f"≥{_fmt(lo)}"


_ARROWS = {"high": "↑", "low": "↓", "normal": ""}
_QUAL_TERMS = {"positive": ["阳性", "弱阳性", "1+", "+"], "negative": ["阴性", "-"]}


def build_report_case(seed: int):
    """生成一份模拟报告文本 + 真值条目列表（[{"name", "flag"}, ...]）。

    数值型条目混用四种排版：完整行(带箭头) / 别名+全角括号 / 无参考范围(规则库兜底) /
    全角冒号+波浪线范围；定性型条目随机阴阳性；末尾附噪声行（不应被识别）。
    每次调用 seed 固定即可复现。"""
    rng = random.Random(seed)
    all_items = list(load_ref_ranges())
    numeric = [it for it in all_items if it["type"] != "qualitative"]
    qual = [it for it in all_items if it["type"] == "qualitative"]
    picked_num = rng.sample(numeric, rng.randint(12, 16))
    picked_qual = rng.sample(qual, rng.randint(2, 3))

    lines = [
        f"华佗检验报告单（模拟） No.{seed:05d}",
        "姓名：测试用户  性别：男  年龄：35",
        "检验项目 结果 单位 参考范围",
    ]
    gt = []
    for it in picked_num:
        value, flag = _sample_value(it, rng)
        ref = _ref_str(it)
        fmt = rng.randrange(4)
        if fmt == 0:
            lines.append(f"{it['name']} {_fmt(value)} {it['unit']} {ref} {_ARROWS[flag]}".rstrip())
        elif fmt == 1:
            lines.append(f"{it['name']}({it['aliases'][0]}) {_fmt(value)}{it['unit']} 参考范围 {ref}")
        elif fmt == 2:
            lines.append(f"{it['aliases'][0]} {_fmt(value)} {it['unit']}")
        else:
            lines.append(f"{it['name']}：{_fmt(value)} {it['unit']} {ref}".replace("-", "～"))
        gt.append({"name": it["name"], "flag": flag})
    for it in picked_qual:
        flag = rng.choice(["negative", "negative", "positive"])
        term = rng.choice(_QUAL_TERMS[flag])
        lines.append(f"{it['name']}({it['aliases'][-1]}) {term}")
        gt.append({"name": it["name"], "flag": flag})
    lines.append("报告时间：2026-12-10 09:30")
    lines.append("本报告仅对该标本负责，解释请咨询临床医生。")
    return "\n".join(lines), gt


def evaluate(cases):
    parse_items = report_parser.parse_items
    totals = {"gt": 0, "found": 0, "flag_ok": 0, "fp": 0}
    fails = []
    for seed in range(cases):
        text, gt = build_report_case(seed)
        res = parse_items(text)
        by_name = {it["name"]: it for it in res["items"]}
        gt_names = {g["name"] for g in gt}
        for g in gt:
            totals["gt"] += 1
            got = by_name.get(g["name"])
            if got is None:
                if len(fails) < 30:
                    fails.append(f"case{seed} 漏识别: {g['name']}")
                continue
            totals["found"] += 1
            if got["flag"] == g["flag"]:
                totals["flag_ok"] += 1
            elif len(fails) < 30:
                fails.append(
                    f"case{seed} 标记错: {g['name']} 期望{g['flag']} 实际{got['flag']} "
                    f"(值{got['value']} 范围{got['ref']})"
                )
        fp = [it["name"] for it in res["items"] if it["name"] not in gt_names]
        totals["fp"] += len(fp)
        if fp and len(fails) < 30:
            fails.append(f"case{seed} 误识别: {fp}")
    return totals, fails


def main():
    ap = argparse.ArgumentParser(description="体检报告解析层确定性评测")
    ap.add_argument("--cases", type=int, default=60, help="模拟报告份数（默认 60）")
    args = ap.parse_args()
    print(f"生成 {args.cases} 份模拟报告并解析评测...")
    totals, fails = evaluate(args.cases)
    gt = max(totals["gt"], 1)
    found = max(totals["found"], 1)
    print(f"生成条目总数(真值): {totals['gt']}")
    print(f"识别率: {totals['found']}/{totals['gt']} = {totals['found'] / gt * 100:.1f}%")
    print(f"标记准确率: {totals['flag_ok']}/{totals['found']} = {totals['flag_ok'] / found * 100:.1f}%")
    print(f"误识别条目: {totals['fp']}")
    if fails:
        print("\n样例失败明细(最多30条):")
        for f in fails:
            print(" -", f)
    print("\n评测完成")


if __name__ == "__main__":
    main()
