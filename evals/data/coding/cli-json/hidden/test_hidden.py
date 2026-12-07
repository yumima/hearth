
import json
from tool import main
def test_json(capsys):
    assert main(["list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [{"name": "alpha", "size": 3}, {"name": "beta", "size": 12}, {"name": "gamma", "size": 7}]
def test_text(capsys):
    main(["list"])
    assert capsys.readouterr().out.splitlines()[1].split() == ["beta", "12"]
