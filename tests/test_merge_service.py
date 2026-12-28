from app.services.merge_service import MergeService, sort_texts_reading_order


def sample_regions():
    return [
        {
            "id": "r1",
            "type": "image",
            "bbox": [100, 100, 300, 300],
            "score": 0.9,
        }
    ]


def sample_text():
    return [
        {
            "text": "图 1 系统架构",
            "score": 0.95,
            "bbox": [130, 180, 260, 210],
            "polygon": [[130, 180], [260, 180], [260, 210], [130, 210]],
        }
    ]


def test_text_is_annotated_with_region():
    service = MergeService()
    texts = service.build_texts(sample_text(), sample_regions())
    assert texts[0]["region"]["id"] == "r1"
    assert texts[0]["region"]["relation"] == "inside"


def test_text_in_region_exclude():
    service = MergeService()
    texts = service.build_texts(sample_text(), sample_regions(), text_in_region="exclude")
    assert texts == []


def test_markdown_contains_region_placeholder_and_bbox():
    service = MergeService()
    regions = service.build_regions(sample_regions())
    texts = service.build_texts(sample_text(), regions)
    markdown = service.build_markdown(regions, texts)
    assert "[IMAGE r1] bbox=[100, 100, 300, 300]" in markdown
    assert "图1系统架构" in markdown


def test_reading_order_groups_same_line_by_x():
    texts = [
        {"text": "丙", "bbox": [800, 42, 900, 112]},
        {"text": "甲", "bbox": [100, 34, 300, 120]},
        {"text": "乙", "bbox": [500, 40, 700, 115]},
        {"text": "下一行", "bbox": [100, 200, 300, 260]},
    ]
    ordered = sort_texts_reading_order(texts)
    assert [item["text"] for item in ordered] == ["甲", "乙", "丙", "下一行"]
    assert [item["line"] for item in ordered] == [0, 0, 0, 1]


def test_markdown_joins_same_visual_line_without_newline():
    service = MergeService()
    texts = [
        {"text": "甲", "bbox": [100, 34, 300, 120], "line": 0},
        {"text": "乙", "bbox": [500, 40, 700, 115], "line": 0},
        {"text": "下一行", "bbox": [100, 200, 300, 260], "line": 1},
    ]
    assert service.build_markdown([], texts) == "甲乙\n下一行"


def test_markdown_region_groups_same_visual_line():
    service = MergeService()
    regions = service.build_regions(sample_regions())
    texts = [
        {
            "text": "图",
            "bbox": [130, 180, 190, 210],
            "line": 0,
            "region": {"id": "r1", "relation": "inside"},
        },
        {
            "text": "1",
            "bbox": [200, 182, 260, 212],
            "line": 0,
            "region": {"id": "r1", "relation": "inside"},
        },
        {
            "text": "第二行",
            "bbox": [130, 240, 260, 270],
            "line": 1,
            "region": {"id": "r1", "relation": "inside"},
        },
    ]
    markdown = service.build_markdown(regions, texts)
    assert "图1\n第二行" in markdown


def test_markdown_removes_internal_newline_and_keeps_ascii_spacing():
    service = MergeService()
    texts = [
        {"text": "第一行\n第二行", "bbox": [100, 34, 300, 120], "line": 0},
        {"text": "Hello", "bbox": [100, 200, 200, 260], "line": 1},
        {"text": "World", "bbox": [220, 200, 320, 260], "line": 1},
    ]
    assert service.build_markdown([], texts) == "第一行第二行\nHello World"


def test_build_texts_merges_same_line_fragments():
    service = MergeService()
    detections = [
        {
            "text": "图中一共有(",
            "score": 0.93,
            "bbox": [99, 34, 482, 120],
            "polygon": [[99, 34], [482, 34], [482, 120], [99, 120]],
        },
        {
            "text": "个三角形，其中有(",
            "score": 0.96,
            "bbox": [614, 42, 1093, 119],
            "polygon": [[614, 42], [1093, 42], [1093, 119], [614, 119]],
        },
        {
            "text": "个钝角三角",
            "score": 1.0,
            "bbox": [1193, 40, 1500, 112],
            "polygon": [[1193, 40], [1500, 40], [1500, 112], [1193, 112]],
        },
        {
            "text": "形，(5",
            "score": 0.97,
            "bbox": [95, 136, 332, 242],
            "polygon": [[95, 136], [332, 136], [332, 242], [95, 242]],
        },
        {
            "text": ")个直角三角形",
            "score": 0.95,
            "bbox": [333, 149, 768, 233],
            "polygon": [[333, 149], [768, 149], [768, 233], [333, 233]],
        },
        {
            "text": "个锐角三角形。",
            "score": 1.0,
            "bbox": [923, 144, 1308, 223],
            "polygon": [[923, 144], [1308, 144], [1308, 223], [923, 223]],
        },
    ]
    texts = service.build_texts(detections, [])
    assert [item["text"] for item in texts] == [
        "图中一共有(个三角形，其中有(个钝角三角",
        "形，(5)个直角三角形个锐角三角形。",
    ]
    assert [item["line"] for item in texts] == [0, 1]
    assert texts[0]["bbox"] == [99.0, 34.0, 1500.0, 120.0]
    assert texts[0]["score"] == 0.93
    assert service.build_markdown([], texts) == (
        "图中一共有(个三角形，其中有(个钝角三角\n形，(5)个直角三角形个锐角三角形。"
    )


def test_markdown_keeps_newline_after_punctuation():
    service = MergeService()
    texts = [
        {"text": "大家好。\n欢迎使用", "bbox": [100, 34, 300, 120], "line": 0},
        {"text": "说明", "bbox": [320, 34, 400, 120], "line": 0},
    ]
    assert service.build_markdown([], texts) == "大家好。\n欢迎使用说明"
