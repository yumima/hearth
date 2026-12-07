
from limits import Config, fetch_limit
c = Config(max_chars=1000)
def test_less(): assert fetch_limit(50, c) == 50
def test_more_is_capped(): assert fetch_limit(10**6, c) == 1000
def test_none(): assert fetch_limit(0, c) == 1000 and fetch_limit(-3, c) == 1000
