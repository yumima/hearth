
from report import page, page_count
items = list(range(25))
def test_pages(): assert page(items, 1) == list(range(10)) and page(items, 2) == list(range(10, 20)) and page(items, 3) == [20, 21, 22, 23, 24]
def test_count(): assert page_count(items) == 3 and page_count([]) == 0 and page_count(list(range(20))) == 2
def test_beyond(): assert page(items, 4) == []
