"""条款拆分：编号格式识别、误命中防护、offset 回溯、超长切分。"""

import re
from pathlib import Path

import pytest

from contract_agent.clauses import split_clauses

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "tech-development-contract.txt"
LABOR_SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "labor-contract.txt"


def test_article_headings_are_split_with_offsets():
    text = "第一条　甲方付款。\n\n第二条　乙方交付。\n\n第三条　双方保密。"
    result = split_clauses(text)

    assert result.method == "article"
    assert [c.clause_no for c in result.clauses] == ["第一条", "第二条", "第三条"]
    assert all(text[c.start : c.end] == c.text for c in result.clauses)


def test_arabic_article_numbers_are_supported():
    text = "第1条 甲方付款。\n第2条 乙方交付。"
    result = split_clauses(text)

    assert result.method == "article"
    assert [c.clause_no for c in result.clauses] == ["第1条", "第2条"]


def test_heading_with_inline_body_is_supported():
    text = "第一条　甲方应于三日内付款。\n第二条　乙方应于五日内交付。"
    result = split_clauses(text)

    assert result.clauses[0].text.startswith("第一条")
    assert "三日内付款" in result.clauses[0].text


def test_reference_inside_body_is_not_treated_as_heading():
    text = (
        "第一条　甲方付款。\n"
        "第二条　双方按第十五条执行，具体见第二十条的约定。\n"
        "第三条　其他。"
    )
    result = split_clauses(text)

    assert len(result.clauses) == 3
    assert result.clauses[1].text.startswith("第二条")


def test_out_of_order_numbering_falls_back_to_single():
    """乱序说明抓到的是正文引用，不是条款边界；宁可不切也不切错。"""
    text = "第十条　甲方付款。\n第九条　乙方交付。"
    result = split_clauses(text)

    assert result.method == "single"
    assert len(result.clauses) == 1


def test_single_heading_is_not_enough_to_split():
    text = "第一条　甲方付款，其余内容按双方另行约定执行。"
    result = split_clauses(text)

    assert result.method == "single"


def test_chinese_numeral_headings_are_supported():
    text = "一、服务内容\n提供技术支持。\n二、服务期限\n一年。"
    result = split_clauses(text)

    assert result.method == "chinese-numeral"
    assert [c.clause_no for c in result.clauses] == ["一", "二"]


def test_numbered_headings_are_supported():
    text = "1. 甲方付款。\n2. 乙方交付。\n3. 双方保密。"
    result = split_clauses(text)

    assert result.method == "numbered"
    assert [c.clause_no for c in result.clauses] == ["1", "2", "3"]


def test_two_numbered_lines_are_not_enough():
    text = "1. 甲方付款。\n2. 乙方交付。"
    result = split_clauses(text)

    assert result.method == "single"


def test_numbered_sub_items_inside_articles_do_not_split():
    """条款内部的 1．2．3． 子项不能当成条款边界。"""
    text = (
        "第一条　违约责任如下：\n1．甲方逾期付款；\n2．乙方逾期交付；\n3．其他。\n"
        "第二条　争议解决。"
    )
    result = split_clauses(text)

    assert result.method == "article"
    assert len(result.clauses) == 2


def test_signature_tail_is_trimmed_from_last_clause():
    text = (
        "第一条　甲方付款。\n"
        "第二条　乙方交付。\n"
        "甲方：（盖章）\n"
        "法定代表人：（签名）\n"
        "年　月　日"
    )
    result = split_clauses(text)

    assert result.clauses[-1].text == "第二条　乙方交付。"


def test_oversized_clause_is_chunked_with_suffix():
    body = "\n".join(f"第{index}行内容。" for index in range(400))
    text = f"第一条　{body}\n第二条　乙方交付。"
    result = split_clauses(text, max_chars=200)

    chunked = [c for c in result.clauses if c.raw_no == "第一条"]
    assert len(chunked) >= 2
    assert chunked[0].clause_no == "第一条-1"
    assert chunked[1].clause_no == "第一条-2"
    assert all(len(c.text) <= 200 for c in chunked)


@pytest.mark.parametrize("text", ["", "   \n\t "])
def test_empty_text_is_rejected(text):
    with pytest.raises(ValueError, match="不能为空"):
        split_clauses(text)


def test_real_sample_splits_into_29_articles():
    text = SAMPLE.read_text(encoding="utf-8")
    result = split_clauses(text)

    assert result.method == "article"
    assert len(result.clauses) == 29
    assert result.clauses[0].clause_no == "第一条"
    assert result.clauses[-1].clause_no == "第二十九条"
    # 每一条都能按 offset 回溯到原文
    assert all(text[c.start : c.end] == c.text for c in result.clauses)
    # 签署块不进入最后一条（第二十九条正文本身含"签字盖章"，所以查签署块特征）
    assert result.clauses[-1].text.endswith("生效。")
    assert "法定代表人" not in result.clauses[-1].text


def test_labor_sample_splits_into_25_articles():
    """对内样本：正文前有"注意事项"和"一、二、"分节，不能干扰条款识别。"""
    text = LABOR_SAMPLE.read_text(encoding="utf-8")
    result = split_clauses(text)

    assert result.method == "article"
    assert len(result.clauses) == 25
    assert result.clauses[0].clause_no == "第一条"
    assert result.clauses[-1].clause_no == "第二十五条"
    assert all(text[c.start : c.end] == c.text for c in result.clauses)
    assert "甲方（盖章）" not in result.clauses[-1].text


def test_unnumbered_long_text_is_chunked_not_truncated():
    """无编号长文本不能整篇塞进一条：判定提示词有长度上限，尾部会被截掉。"""
    text = "甲" * 2200 + "尾部标记"

    result = split_clauses(text)

    assert result.method == "single-chunked"
    assert len(result.clauses) > 1
    assert result.clauses[-1].text.endswith("尾部标记")
    assert "".join(clause.text for clause in result.clauses) == text
    assert all(
        result.clauses[index].end == result.clauses[index + 1].start
        for index in range(len(result.clauses) - 1)
    )


def test_single_long_line_inside_numbered_clause_is_hard_split():
    """整段不换行的条款也要切：只按行切会留下一块永远超长的文本。"""
    text = "第一条 " + "乙" * 1500 + "\n第二条 短。"

    result = split_clauses(text)

    assert [clause.clause_no for clause in result.clauses] == ["第一条-1", "第一条-2", "第二条"]
    assert all(len(clause.text) <= 800 for clause in result.clauses)
    assert "".join(
        clause.text for clause in result.clauses if clause.clause_no.startswith("第一条")
    ).startswith("第一条 乙")


def test_preamble_before_first_clause_is_kept():
    """第一条之前的抬头与双方信息也是合同内容，不能直接丢弃。"""
    text = "合同编号：A-1\n甲方：甲公司\n第一条 甲。\n第二条 乙。\n第三条 丙。"

    result = split_clauses(text)

    assert len(result.clauses) == 3
    assert "合同编号：A-1" in result.clauses[0].text
    assert result.clauses[0].start == 0


CONTRACT_WITH_SECTIONS = """第一条 本合同期限为一年。

二、工作内容和工作地点

第二条 乙方从事技术开发工作。

三、劳动报酬

第三条 甲方按月支付工资。
"""


def test_section_heading_belongs_to_the_next_clause():
    """区段标题划给下一条，不再挂在上一条尾巴上（P2-9）。"""
    result = split_clauses(CONTRACT_WITH_SECTIONS)

    assert [clause.clause_no for clause in result.clauses] == ["第一条", "第二条", "第三条"]
    # 上一条的正文干净了
    assert not result.clauses[0].text.endswith("工作内容和工作地点")
    # 标题落到下一条开头
    assert result.clauses[1].text.startswith("二、工作内容和工作地点")
    assert result.clauses[2].text.startswith("三、劳动报酬")


def test_section_heading_move_keeps_offsets_and_loses_no_text():
    result = split_clauses(CONTRACT_WITH_SECTIONS)
    source = CONTRACT_WITH_SECTIONS.replace("\r\n", "\n")

    assert all(source[clause.start : clause.end] == clause.text for clause in result.clauses)
    # 每个标题只出现一次，且没有被吞掉
    for heading in ("二、工作内容和工作地点", "三、劳动报酬"):
        assert sum(clause.text.count(heading) for clause in result.clauses) == 1


def test_labor_sample_has_no_heading_left_on_the_previous_clause():
    text = LABOR_SAMPLE.read_text(encoding="utf-8")
    result = split_clauses(text)

    for clause in result.clauses:
        last_line = clause.text.splitlines()[-1]
        assert not re.match(r"^[一二三四五六七八九十]+、", last_line), (
            f"{clause.clause_no} 末尾仍带出区段标题：{last_line}"
        )

    led = [clause for clause in result.clauses if re.match(r"^[一二三四五六七八九十]+、", clause.text)]
    assert len(led) == 9
    assert all(text[clause.start : clause.end] == clause.text for clause in result.clauses)


def test_chinese_numeral_mode_still_treats_headings_as_clauses():
    """一、二、本身就是编号时，标题就是条款起点，不能再往后挪。"""
    text = "一、甲方的义务\n甲方付款。\n\n二、乙方的义务\n乙方交付。\n"
    result = split_clauses(text)

    assert result.method == "chinese-numeral"
    assert [clause.clause_no for clause in result.clauses] == ["一", "二"]
    assert result.clauses[0].text.startswith("一、")
    assert result.clauses[1].text.startswith("二、")
