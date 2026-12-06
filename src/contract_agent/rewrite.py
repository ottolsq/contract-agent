"""查询改写：把口语问题改写成语料里真实出现的法条术语。

**为什么需要**
W3 实测的 4 道完全召回不到的题（labor-02 / civil-10 / tech-01 / tech-09）逐条排查后，
排除了索引缺失、切分错误和域过滤，结论是词汇鸿沟：问题用口语描述
（"离职后不得从事同类业务"），法条用术语（"竞业限制"）。512 维向量跨不过去。

**代价与边界**
每题多一次模型调用，所以默认关闭（@config.Settings.query_rewrite）。改写失败退回原
问题——它是增强项，不能变成检索的单点故障。

**为什么只用在"用户提问"这一侧**
判定环节的 `search_law` 是模型自己生成的查询，本来就用法律语汇；一次审查有
几十次工具调用，逐次改写会把调用量翻倍。
"""

from __future__ import annotations

from .config import Settings
from .llm import UsageMeter, complete

MAX_REWRITE_CHARS = 60

_SYSTEM = """你是法律检索助手。把用户的口语问题改写成适合检索法条条文的查询。

规则：
- 只输出改写后的查询本身，不要解释、不要引号、不要编号、不要换行
- 用法律术语替换口语说法（例："离职后不能去同行" → "竞业限制 期限 经济补偿"）
- 保留问题里的具体事实（主体、期限、金额、比例），不要编造法条号
- 长度控制在 30 字以内"""


def build_rewrite_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": question.strip()},
    ]


def clean_rewrite(raw: str) -> str:
    """模型输出往往是"改写结果 + 解释"或带引号，这里只取第一行并去掉包裹符号。"""
    text = raw.strip()
    if not text:
        return ""
    first = text.splitlines()[0].strip()
    for quote in ('"', "'", "「", "」", "“", "”"):
        first = first.strip(quote)
    return first.strip()[:MAX_REWRITE_CHARS]


async def rewrite_query(
    question: str, settings: Settings, meter: UsageMeter | None = None
) -> str:
    """改写失败时返回原问题，不抛异常——检索不能因为改写挂了而失败。"""
    if not question.strip():
        return question
    try:
        raw = await complete(
            settings,
            build_rewrite_messages(question),
            temperature=0.0,
            max_tokens=64,
            on_usage=meter.add if meter else None,
        )
    except Exception:  # noqa: BLE001 - 改写是增强项，任何失败都退回原文
        return question
    return clean_rewrite(raw) or question
