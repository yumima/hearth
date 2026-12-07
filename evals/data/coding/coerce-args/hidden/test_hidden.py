
from args import check
S = {"properties": {"n": {"type": "integer"}, "b": {"type": "boolean"}, "s": {"type": "string"}}, "required": ["s"]}
def test_coerce():
    a = {"s": "x", "n": "40", "b": "true"}
    assert check(a, S) is None and a == {"s": "x", "n": 40, "b": True}
    a = {"s": "x", "n": 7.0, "b": "false"}
    assert check(a, S) is None and a["n"] == 7 and a["b"] is False
def test_errors():
    assert check({"n": 1}, S) == "missing s"
    assert check({"s": "x", "n": "4.5"}, S) == "n should be integer"
    assert check({"s": "x", "n": 7.5}, S) == "n should be integer"
    assert check({"s": 3}, S) == "s should be string"
def test_bool_is_not_int():
    assert check({"s": "x", "n": True}, S) == "n should be integer"
