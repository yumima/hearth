
import copy
from settings import merge
D = {"a": 1, "n": {"x": 1, "y": [1, 2]}, "l": [1]}
def test_merge():
    assert merge(D, {"n": {"x": 2}, "l": [9]}) == {"a": 1, "n": {"x": 2, "y": [1, 2]}, "l": [9]}
def test_inputs_untouched():
    d, o = copy.deepcopy(D), {"n": {"x": 5}}
    merge(d, o); merge(d, {"a": 3})
    assert d == D and o == {"n": {"x": 5}}
def test_independent_results():
    r = merge(D, {})
    r["n"]["x"] = 99
    assert D["n"]["x"] == 1
