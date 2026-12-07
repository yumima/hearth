
from limits import Config, fetch_limit
def test_default(): assert fetch_limit(0, Config()) == 20000
