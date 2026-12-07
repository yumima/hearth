
import json
from jsonfix import drop_trailing_commas as d
def test_object(): assert json.loads(d('{"a": 1,}')) == {"a": 1}
def test_array_newline(): assert json.loads(d('[1, 2,\n ]')) == [1, 2]
def test_nested(): assert json.loads(d('{"a": [1,], "b": {"c": 2,},}')) == {"a": [1], "b": {"c": 2}}
def test_string_kept(): assert json.loads(d('{"code": "f(a,)", "x": [1,],}')) == {"code": "f(a,)", "x": [1]}
def test_escaped_quote(): assert json.loads(d('{"s": "say \\"hi,]\\"", }')) == {"s": 'say "hi,]"'}
def test_untouched(): assert d('{"a": 1, "b": 2}') == '{"a": 1, "b": 2}'
