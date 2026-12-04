"""CASG 提示词模板。

包含两类提示词：

* 要点分解（rubric decomposition）：由题目与参考作答生成要点量规。
* 要点覆盖评估（keypoint coverage）：沿用 CASG 方法论，逐要点判定 full/partial/missing。

模板与论文一致，且可被调用方覆盖（见 ``decompose`` / ``evaluate`` 的 ``prompt`` 参数）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .schema import Keypoint, Question

# ---------------------------------------------------------------------------
# 环节①：要点分解
# ---------------------------------------------------------------------------

DECOMPOSE_SYSTEM_PROMPT = """你是一位资深命题与教研专家。你的任务是把一道主观题按三层结构拆解为量规：题目 -> 评分点 -> 子点。

== 三层结构 ==
1. 评分点层：该题应涉及的关键概念，每个评分点有独立满分，各评分点满分之和等于题目满分。
2. 子点层：每个评分点内部的具体细节或关键概念。子点是覆盖评估的最小单位，必须能被独立判定学生是否覆盖。

== 拆解原则 ==
1. 评分点之间相互独立，覆盖该题全部得分维度，合并后支撑满分。
2. 每个评分点需包含两类信息：
   - 评分要点（description）：该评分点考察的核心主题，用于判断学生是否涉及。
   - 详细答案（reference_answer）：标准答案表述，用于判断学生是否全面、准确。
3. 每个评分点须进一步分解为 2 个及以上子点，子点用简洁短语表述，彼此不重叠、不遗漏。
4. 子点分解在评估前一次确定，对同一题目的所有学生答案保持一致。

== 输出格式 ==
严格以 JSON 输出，不要包含多余内容：
{
  "keypoints": [
    {
      "keypoint_id": "1",
      "name": "评分点名称",
      "max_score": 分值,
      "description": "评分要点",
      "reference_answer": "详细答案",
      "subpoints": [
        {"subpoint_id": "1.1", "text": "子点描述"},
        {"subpoint_id": "1.2", "text": "子点描述"}
      ]
    }
  ]
}"""


def build_decompose_user_prompt(
    question: Question,
    reference_answers: Optional[List[str]] = None,
) -> str:
    refs = [r for r in (reference_answers or []) if r and r.strip()]
    if refs:
        ref_block = "\n\n".join(f"【满分作答 {i + 1}】\n{r.strip()}" for i, r in enumerate(refs))
        ref_section = f"\n=== 参考作答（代表该题最优、完整、稳定的表述）===\n{ref_block}\n"
    else:
        ref_section = "\n（未提供参考作答，请依据题目本身推断标准答案。）\n"

    return f"""请为以下主观题拆解三层量规：题目 -> 评分点 -> 子点，并为每个评分点分配分值。

=== 题目信息 ===
题目ID: {question.question_id}
题目满分: {question.max_score}
题目内容:
{question.question_text}
{ref_section}
请严格按 JSON 格式输出量规，每个评分点必须给出 subpoints 子点列表。"""


# ---------------------------------------------------------------------------
# 环节②：要点覆盖评估
# ---------------------------------------------------------------------------

EVALUATE_SYSTEM_PROMPT = """你是一位严谨的评分分析师。你的任务是在子点粒度上，精确评估学生答案对每个评分点的覆盖情况。

== 评判单位 ==
每个评分点由若干子点组成。请逐子点判断学生答案是否覆盖该子点，再据此汇总评分点的覆盖状态。

== 两重依据 ==
- 评分要点（description）：该评分点考察的核心主题，判断学生是否涉及。
- 详细答案（reference_answer）：标准答案表述，作为子点覆盖判定的依据。

== 严格性要求 ==
不能因为"核心思想等价"就判定子点被覆盖：
- 每个专业术语、具体数字、关键概念都必须显式出现
- "等价表述"指完全不同的词但表达完全相同的概念
- 只提到现象未提机制、只提部分要素、以模糊描述替代专业术语，均不算等价

== 覆盖状态判定（按子点覆盖数汇总）==
- "full"：全部子点被覆盖
- "partial"：覆盖部分子点
- "missing"：未覆盖任何子点

== 输出格式 ==
以 JSON 格式输出，只包含判定结果，不要输出任何解释性文字：
{
  "keypoints": [
    {
      "keypoint_id": "评分点ID",
      "status": "full" | "partial" | "missing",
      "covered_subpoints": ["被覆盖的子点ID"],
      "missing_subpoints": ["未覆盖的子点ID"]
    }
  ]
}

== 注意事项 ==
1. covered_subpoints 与 missing_subpoints 必须且只能使用给定子点的 subpoint_id，两者并集恰为该评分点的全部子点，交集为空。
2. 只评估覆盖情况，不计算最终分数。
3. 判定以子点为最小单位：学生答案显式出现该子点的关键概念，或给出明确等价表述，即判为已覆盖；完全未涉及该子点才判为未覆盖。
4. 存疑时倾向判为已覆盖，即宁可判为部分覆盖，也不要误判为完全未涉及。
5. 输出务必紧凑，不要添加额外字段。"""


def build_evaluate_user_prompt(
    question_id: str,
    question_text: str,
    answer_text: str,
    keypoints: List[Keypoint],
    max_answer_chars: int = 3000,
) -> str:
    answer_text = (answer_text or "").strip()[:max_answer_chars]

    lines: List[str] = []
    for kp in keypoints:
        lines.append(f'keypoint_id="{kp.keypoint_id}" | {kp.name}（满分 {kp.max_score:g}）')
        lines.append(f"  【评分要点】{kp.description}")
        lines.append(f"  【详细答案】{kp.reference_answer}")
        if kp.subpoints:
            lines.append("  【子点】")
            for sp in kp.subpoints:
                lines.append(f"    - {sp.subpoint_id or '-'}: {sp.text}")
        lines.append("")
    rubric_text = "\n".join(lines).strip()

    score_lines = "\n".join(f"  - 评分点 {kp.keypoint_id}: {kp.max_score:g} 分" for kp in keypoints)
    scores_section = f"""
【各评分点分值】
{score_lines}
分值仅作参考，你只需判定覆盖情况，不需输出分数。
"""

    return f"""请对以下学生答案进行逐子点覆盖度评估。

=== 题目信息 ===
题目ID: {question_id}

【题目内容】
{question_text}

【评分标准】
{rubric_text}
{scores_section}
【学生答案】
{answer_text}

请严格按 JSON 输出：keypoint_id 必须与上面给出的值完全一致（原样照抄），并为每个评分点给出 covered_subpoints 与 missing_subpoints，使用上述给出的子点 ID。"""


def parse_decompose_response(obj: Dict, question: Question) -> List[Keypoint]:
    """把要点分解的 JSON 响应规整为 :class:`Keypoint` 列表，必要时按满分缩放分值。"""
    from .schema import DataFormatError

    raw = obj.get("keypoints")
    if not isinstance(raw, list) or not raw:
        raise DataFormatError("要点分解响应缺少非空 keypoints")

    kps = [Keypoint.from_dict(k) for k in raw]
    total = sum(kp.max_score for kp in kps)
    if total <= 0:
        # 未给出分值：等分
        each = question.max_score / len(kps)
        for kp in kps:
            kp.max_score = each
    elif abs(total - question.max_score) > 1e-6:
        # 分值之和不等于满分：线性缩放到题目满分
        scale = question.max_score / total
        for kp in kps:
            kp.max_score = round(kp.max_score * scale, 6)
    return kps


# ---------------------------------------------------------------------------
# 环节①-补：子点分解（保留既有评分点，仅补子点）
# ---------------------------------------------------------------------------

SUBSPLIT_SYSTEM_PROMPT = """你是一位资深教研专家。给定一道主观题及其已经确定的评分点，请为每个评分点分解出若干「子点」。

== 子点要求 ==
1. 子点是该评分点内部的具体细节或关键概念，是覆盖评估的最小单位。
2. 每个评分点分解为 2 到 6 个子点，用简洁短语表述，彼此不重叠、不遗漏。
3. 子点应源自【详细答案】，能被独立判定学生是否覆盖。
4. 不要改动评分点本身，只为每个评分点补充子点。

== 输出格式 ==
严格以 JSON 输出，不要包含多余内容：
{
  "keypoints": [
    {"keypoint_id": "与输入完全一致的 keypoint_id", "subpoints": ["子点1", "子点2"]}
  ]
}
注意：keypoint_id 必须原样照抄输入中给出的值，不要改写、不要添加文字。"""


def build_subpoint_user_prompt(question: Question) -> str:
    lines: List[str] = []
    for kp in question.keypoints:
        lines.append(f'keypoint_id="{kp.keypoint_id}" | {kp.name}（满分 {kp.max_score:g}）')
        if kp.description:
            lines.append(f"  评分要点：{kp.description}")
        if kp.reference_answer:
            lines.append(f"  详细答案：{kp.reference_answer}")
        lines.append("")
    kp_text = "\n".join(lines).strip()
    return f"""请为以下题目的每个评分点分解子点。

=== 题目 ===
题目ID: {question.question_id}
题目内容:
{question.question_text}

=== 评分点 ===
{kp_text}

要求：输出的 keypoint_id 必须与上面给出的值完全一致（原样照抄）。
请严格按 JSON 输出每个评分点的 subpoints。"""


def _normalize_keypoint_id(raw: Any, question: Question) -> str:
    """把模型返回的 keypoint_id 规整到量规中的真实 id（容忍 '评分点 1' 之类的写法）。"""
    import re

    s = str(raw).strip()
    ids = {kp.keypoint_id for kp in question.keypoints}
    if s in ids:
        return s
    digits = re.sub(r"[^0-9.]", "", s)
    if digits in ids:
        return digits
    m = re.search(r"(\d+)\s*$", s)
    if m and m.group(1) in ids:
        return m.group(1)
    return s


def parse_subpoint_response(obj: Dict, question: Question) -> Dict[str, List["Subpoint"]]:
    """解析子点分解响应，返回 ``{keypoint_id: [Subpoint, ...]}``；缺 id 的子点自动编号。"""
    from .schema import DataFormatError, Subpoint

    raw = obj.get("keypoints")
    if not isinstance(raw, list):
        raise DataFormatError("子点分解响应缺少 keypoints 列表")
    out: Dict[str, List[Subpoint]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        kp_id = _normalize_keypoint_id(item.get("keypoint_id", item.get("id", "")), question)
        subs: List[Subpoint] = []
        for i, s in enumerate(item.get("subpoints", []) or []):
            sp = Subpoint.from_dict(s)
            if not sp.subpoint_id:
                sp = Subpoint(subpoint_id=f"{kp_id}.{i + 1}", text=sp.text)
            subs.append(sp)
        if subs:
            out[kp_id] = subs
    return out
