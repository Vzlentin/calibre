"""Each rule of `lint.py` finds what it is for: `uvx pytest python/test_lint.py`."""

import lint


def rules(found: list[lint.Finding]) -> list[str]:
    return [finding.rule for finding in found]


def uses(user: str, home: str, shown: bool = False) -> list[str]:
    return rules(lint.graph_findings({"name": (home, shown)}, {"name": {user}}))


def test_a_module_uses_only_what_its_line_says():
    assert uses("data/panel", "conformal/score", shown=True) == ["arrow"]
    assert uses("conformal/pools", "conformal/methods/bci", shown=True) == ["arrow"]
    assert uses("inventory/policy", "conformal/bounds", shown=True) == []


def test_a_private_name_leaves_its_module_only_through_a_door():
    assert uses("inventory/rollout", "conformal/replay") == ["door"]
    assert uses("inventory/rollout", "data/layout") == []
    assert uses("inventory/rollout", "inventory/policy") == []


def test_a_method_uses_what_a_method_of_a_user_can_use():
    assert uses("conformal/methods/aci", "conformal/calibrator") == ["socket"]
    assert uses("conformal/methods/aci", "conformal/calibrator", shown=True) == []
    assert uses("conformal/methods/aci", "numbers/checks") == []
    assert uses("combine/combiners", "data/layout") == ["socket"]


def test_two_files_do_not_need_each_other():
    homes = {"a": ("data/panel", True), "b": ("data/rows", True)}
    assert rules(lint.graph_findings(homes, {"a": {"data/rows"}, "b": {"data/panel"}})) == ["cycle"]
    assert lint.graph_findings(homes, {"a": {"data/rows"}}) == []


def test_size_words_and_docs():
    assert rules(lint.text_findings("data/panel", "x\n" * (lint.FILE_LINES + 1))) == ["long-file"]
    long = "fn a() {\n" + "    x\n" * lint.FUNCTION_LINES + "}\n"
    assert rules(lint.text_findings("data/panel", long)) == ["long-function"]
    assert rules(lint.text_findings("data/panel", "pub fn a() {}\n")) == ["undocumented"]
    assert rules(lint.text_findings("data/panel", "/// What it does.\n@inline\npub fn a() {}\n")) == []
    assert rules(lint.text_findings("data/panel", 'fail "no sales"\n')) == ["trade"]
    assert rules(lint.text_findings("inventory/policy", 'fail "no sales"\n')) == []
    assert rules(lint.text_findings("data/panel", "x" * (lint.WIDTH + 1))) == ["wide"]
    assert rules(lint.text_findings("util/panel", "")) == ["module"]


def test_no_history_and_no_second_copy():
    assert rules(lint.any_text_findings("core/a", "let a = 1 // It now returns 1")) == ["history"]
    assert lint.any_text_findings("core/a", "// It returns 1") == []
    body = "fn {}() {{\n    " + "let a = b + c\n    " * 5 + "\n}}\n"
    assert rules(lint.twin_findings({"a": body.format("one"), "b": body.format("two")})) == ["twin"]


def test_tests_that_need_no_private_name_live_outside_of_the_library():
    homes = {"hidden": ("numbers/checks", False), "shown": ("data/panel", True)}
    files = {
        "core/numbers/checks": "",
        "core/data/panel": "",
        "core/tests/numbers/checks_tests": "",
        "core/tests/data/panel_tests": "",
        "core/data/panel_tests": "",
    }
    users = {"hidden": {"tests/numbers/checks_tests"}, "shown": {"tests/data/panel_tests"}}
    found = lint.test_findings(files, homes, users)
    assert sorted(finding.where for finding in found) == ["core/data/panel_tests", "core/tests/data/panel_tests"]
