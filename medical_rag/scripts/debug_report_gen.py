"""单条体检报告生成调试：定位解读卡生成空的原因。

用法（在 E:\\medical 下运行）:
    python -X utf8 medical_rag/scripts/debug_report_gen.py [seed]

步骤：
1. 初始化生产系统（与评测脚本一致）
2. 生成 seed 号模拟报告 -> 解析 -> 拼 question -> 检索 chunks
3. 调 generate_report_card（产品路径），打印返回
4. 若为空：用同一 LLM 直接 invoke 相同 prompt，打印原始 AIMessage（content / finish_reason）
5. 对照：调 Batch A 的 generate_answer，确认网关此刻对普通问答 prompt 正常
"""
import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
RAG_DIR = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from dotenv import load_dotenv
load_dotenv(str(RAG_DIR / ".env"))
load_dotenv()

from eval_report_parse import build_report_case
from config import MedicalConfig
from main import MedicalSystem
from kb_modules.report_parser import parse_items, FLAG_CN

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0

cfg = MedicalConfig()
cfg.data_path = str(RAG_DIR.parent / "Huatuo-Lite" / "format_data.jsonl")
cfg.index_save_path = str(RAG_DIR / "vector_index")
print("初始化系统...")
system = MedicalSystem(cfg)
system.initialize_system()
system.build_knowledge_base()

text, gt = build_report_case(seed)
items = parse_items(text)["items"]
print(f"seed={seed} 报告文本 {len(text)} 字, 解析条目 {len(items)}, 真值异常 {sum(1 for g in gt if g['flag'] != 'normal')}")

lines = ["[体检报告解析结果]"]
for it in items:
    lines.append(f"- {it['name']}: 结果 {it['value']} | 参考范围 {it['ref']} | 标记 {FLAG_CN.get(it['flag'], it['flag'])}")
lines.append("[报告原文]")
lines.append(text[:1500])
question = "\n".join(lines)

chunks = system.retrieval.hybrid_search("体检异常指标 原因 建议", top_k=5)
ctx = system.generation._build_context(chunks)
print(f"chunks={len(chunks)}, question={len(question)} 字, context={len(ctx)} 字")

print("\n=== 1) generate_report_card（产品路径）===")
answer = system.generation.generate_report_card(question, chunks)
print(f"len={len(answer or '')}, repr 前 300 字: {(answer or '')!r}"[:300])

if not answer or len((answer or '').strip()) < 20:
    print("\n=== 2) 原始 LLM 调用（同 prompt 模板，取 AIMessage）===")
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.messages import HumanMessage

    template = """你是一位专业、严谨、有同理心的医疗健康助手。请严格依据下方的体检报告解析结果与检索到的参考问答，生成一份"报告解读卡"。

报告解析结果:
{report_block}

检索到的参考问答:
{context}

输出要求:
- 严格使用以下 Markdown 结构，章节标题行以 "## " 开头，共三个章节，不要增加或遗漏章节:
## 报告摘要
（用一两句话概括整体情况）
## 异常项解读
（仅解读标记为偏高/偏低/阳性的条目，每条格式: "- 项目名（结果，参考范围）：通俗解读与建议"；解读必须依据参考问答，不得编造；参考问答未覆盖的项目如实说明"现有参考资料未覆盖，建议咨询医生"）
## 就医建议
（给出就诊科室建议；结尾必须使用固定收尾句"建议您必要时到XX科就诊，由医生进一步评估"；涉及急重指标明显异常时提醒及时就医，急救提醒使用固定句式"如出现……等急重表现，请立即就医或拨打120"，不得改写或增删）
- 不做确定性诊断，不给出处方药剂量用法
- 不要提及"参考1/参考2"等编号

解读卡:"""
    full = template.format(report_block=question, context=ctx)
    print(f"完整 prompt {len(full)} 字")
    ai = system.generation.llm.invoke([HumanMessage(content=full)])
    print(f"content len={len(ai.content or '')}, repr 前 300 字: {(ai.content or '')!r}"[:300])
    print(f"response_metadata: {ai.response_metadata}")

print("\n=== 3) 对照：generate_answer（Batch A 普通问答链，同网关同 LLM）===")
a2 = system.generation.generate_answer("感冒了怎么办", chunks, None)
print(f"len={len(a2 or '')}, 前 150 字: {(a2 or '')[:150]!r}")
