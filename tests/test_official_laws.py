from docx import Document

from contract_agent.laws import parse_law_docx


def test_parses_official_docx(tmp_path):
    path = tmp_path / "demo.docx"
    document = Document()
    for text in [
        "中华人民共和国劳动合同法",
        "（2012年12月28日修正）",
        "目　　录",
        "第一章　总　　则",
        "第二章　劳动合同的订立",
        "第一章　总　　则",
        "第一条　为了完善劳动合同制度，制定本法。",
        "第二条　中华人民共和国境内的企业适用本法。",
        "国家机关、事业单位适用本法。",
        "第二章　劳动合同的订立",
        "第七条　用人单位自用工之日起即与劳动者建立劳动关系。",
    ]:
        document.add_paragraph(text)
    document.save(path)

    articles = parse_law_docx(path)

    assert [article.article for article in articles] == ["第一条", "第二条", "第七条"]
    assert articles[0].law == "中华人民共和国劳动合同法"
    assert articles[0].chapter == "第一章 总 则"
    assert articles[0].domain == "labor"
    assert articles[1].text == (
        "中华人民共和国境内的企业适用本法。\n国家机关、事业单位适用本法。"
    )
    assert articles[2].article_no == 7


def test_official_wins_over_mirror_for_the_same_law(tmp_path):
    """P2-5：能拿官方就拿官方——同名法律出现两次时，镜像版本必须被丢弃。"""
    import importlib.util
    import sys
    from pathlib import Path

    from contract_agent.laws import Article

    script = Path(__file__).resolve().parents[1] / "scripts" / "import_official_laws.py"
    spec = importlib.util.spec_from_file_location("import_official_laws", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules["import_official_laws"] = module
    spec.loader.exec_module(module)

    def make(law: str, number: int, source: str) -> Article:
        return Article(
            law=law,
            article=f"第{number}条",
            article_no=number,
            chapter="",
            text=f"{law}正文",
            source=source,
            domain="tech",
        )

    official = [make("计算机软件保护条例", 11, "official.docx")]
    fallback = [
        make("计算机软件保护条例", 11, "mirror.md"),
        make("计算机软件保护条例", 13, "mirror.md"),
        make("工资支付暂行规定", 1, "mirror.md"),
    ]

    composed = module.compose(official, fallback)

    assert [(item.law, item.article_no) for item in composed] == [
        ("工资支付暂行规定", 1),
        ("计算机软件保护条例", 11),
    ]
    assert composed[-1].source == "official.docx"
