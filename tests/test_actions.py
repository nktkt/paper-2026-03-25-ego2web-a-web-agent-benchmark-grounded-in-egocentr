"""Tests for web action space."""

from ego2web.actions import parse_action_string, validate_action


class TestValidateAction:
    def test_valid_navigate(self):
        assert validate_action("navigate", "https://amazon.com") == []

    def test_valid_click(self):
        assert validate_action("click", "button") == []

    def test_valid_input(self):
        assert validate_action("input", "search_box", "query") == []

    def test_valid_scroll(self):
        assert validate_action("scroll") == []

    def test_invalid_type(self):
        errors = validate_action("fly")
        assert len(errors) > 0

    def test_missing_target(self):
        errors = validate_action("navigate")
        assert len(errors) > 0

    def test_missing_value(self):
        errors = validate_action("input", "field")
        assert len(errors) > 0


class TestParseAction:
    def test_navigate(self):
        atype, target, value = parse_action_string("navigate https://amazon.com")
        assert atype == "navigate"
        assert target == "https://amazon.com"

    def test_input(self):
        atype, target, value = parse_action_string("input search 'blue headphones'")
        assert atype == "input"
        assert target == "search"
        assert value == "blue headphones"

    def test_scroll(self):
        atype, target, value = parse_action_string("scroll down")
        assert atype == "scroll"

    def test_empty(self):
        atype, target, value = parse_action_string("")
        assert atype == ""
