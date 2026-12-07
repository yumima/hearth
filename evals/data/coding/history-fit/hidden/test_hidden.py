
from history import fit
def U(t): return {"role": "user", "content": t}
def A(t): return {"role": "assistant", "content": t}
S1, S2 = {"role": "system", "content": "be kind"}, {"role": "system", "content": "be brief"}
def test_keeps_systems():
    msgs = [S1, U("x" * 400), A("y" * 400), S2, U("q"), A("a")]
    out = fit(msgs, 60)
    assert out[:2] == [S1, S2] and out[-2:] == [U("q"), A("a")] and U("x" * 400) not in out
def test_all_fit():
    msgs = [S1, U("a"), A("b")]
    assert fit(msgs, 10**6) == msgs
def test_starts_at_user():
    msgs = [S1, U("x" * 40), A("y" * 400), U("q"), A("a")]
    out = fit(msgs, 40)
    assert out == [S1, U("q"), A("a")]
