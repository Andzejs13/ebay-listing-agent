import json

import agent


def test_check_title_flags_long_title():
    result = agent.check_title("x" * 141)
    assert not result["ok"]


def test_shipping_class_and_bad_input():
    assert agent.estimate_uk_shipping(0.8, 40)["parcel_class"] == "small parcel"
    try:
        agent.estimate_uk_shipping(0, 40)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_missing_fields():
    result = agent.missing_fields(json.dumps({"brand": "B"}))
    assert "size" in result["missing"]
    assert not result["ready_to_draft"]


def test_dry_run_and_v2_cache():
    item = json.load(open("sample_item.json", encoding="utf-8"))
    result = agent.dry_run(item, "v2")
    assert result["stats"]["tool_calls"] == 4
    assert result["tools"]["missing_fields"]["ready_to_draft"]
    stats = {"model_calls": 0, "tool_calls": 0, "tool_errors": 0, "cache_hits": 0}
    cache = {}
    agent.run_tool("check_title", {"title": "A perfectly normal listing title"}, cache, stats)
    agent.run_tool("check_title", {"title": "A perfectly normal listing title"}, cache, stats)
    assert stats["tool_calls"] == 1 and stats["cache_hits"] == 1


if __name__ == "__main__":
    test_check_title_flags_long_title()
    test_shipping_class_and_bad_input()
    test_missing_fields()
    test_dry_run_and_v2_cache()
    print("all tests passed")
