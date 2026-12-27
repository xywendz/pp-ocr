from app.core.text_format import clean_ocr_text, format_layout_text
from app.services.merge_service import MergeService


def test_clean_ocr_text_removes_extra_spaces_and_newlines():
    assert clean_ocr_text("  中  文 \n 内　容 \t ") == "中文内容"
    assert clean_ocr_text("第一行\r\n第二行") == "第一行第二行"
    assert clean_ocr_text("第 1 章\nHello  World") == "第1章Hello World"


def test_clean_ocr_text_keeps_ascii_word_spacing_and_fixes_punctuation():
    assert clean_ocr_text("Hello   World , yes !") == "Hello World, yes!"
    assert clean_ocr_text("（ Hello ） 测试") == "（Hello）测试"
    assert clean_ocr_text("A\u200bB\ufeff") == "AB"


def test_clean_ocr_text_keeps_newline_after_punctuation():
    assert clean_ocr_text("第一行。\n第二行") == "第一行。\n第二行"
    assert clean_ocr_text("标题：\n内容") == "标题：\n内容"
    assert clean_ocr_text("Hello,\r\nWorld") == "Hello,\nWorld"
    assert clean_ocr_text("第一行。\n\n  第二行，\n第三行 ") == "第一行。\n第二行，\n第三行"
    assert clean_ocr_text("第一行\n。第二行") == "第一行。第二行"


def test_format_layout_text_collapses_blank_lines_and_trailing_spaces():
    raw = "  第一行   \n\n\n  第二行 \t\n\n"
    assert format_layout_text(raw) == "第一行\n\n第二行"


def test_format_layout_text_cleans_region_indent():
    raw = "[IMAGE r1] bbox=[0, 0, 10, 10]\n  图 1 \n\n  说明 文字\n"
    assert format_layout_text(raw) == "[IMAGE r1] bbox=[0, 0, 10, 10]\n图1\n\n说明文字"


def test_build_texts_cleans_recognized_text():
    detections = [
        {
            "text": "  图 1\n 系统架构 ",
            "score": 0.95,
            "bbox": [10, 10, 100, 40],
            "polygon": [[10, 10], [100, 10], [100, 40], [10, 40]],
        },
        {
            "text": " \u200b ",
            "score": 0.95,
            "bbox": [10, 50, 100, 80],
            "polygon": [[10, 50], [100, 50], [100, 80], [10, 80]],
        },
    ]
    texts = MergeService().build_texts(detections, [])
    assert len(texts) == 1
    assert texts[0]["text"] == "图1系统架构"
