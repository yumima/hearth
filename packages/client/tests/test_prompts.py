"""What a chat sends each turn: hearth's system prompt when it has none, and a
history held to its share of the model's context, counted in tokens."""

from __future__ import annotations

from hearth_client import prompts


def test_a_chat_without_a_system_prompt_gets_hearths_with_the_date():
    out = prompts.with_system([{"role": "user", "content": "hi"}])
    assert out[0]["role"] == "system" and "hearth" in out[0]["content"] and "{today}" not in out[0]["content"]
    own = [{"role": "system", "content": "tutor"}, {"role": "user", "content": "hi"}]
    assert prompts.with_system(own) is own
    assert prompts.with_system([{"role": "user", "content": "x"}], "Be terse.")[0]["content"] == "Be terse."
    assert prompts.with_system([{"role": "user", "content": "x"}], "none") == [{"role": "user", "content": "x"}]


def test_tokens_are_estimated_on_the_high_side_for_cjk():
    assert prompts.estimate_tokens("a" * 400) == 101
    assert prompts.estimate_tokens("日本語" * 100) == 301


def test_the_newest_turns_that_fit_are_sent():
    turns = []
    for i in range(20):
        turns += [{"role": "user", "content": f"q{i} " + "x" * 400}, {"role": "assistant", "content": "a" * 400}]
    msgs = [{"role": "system", "content": "s"}, *turns]
    out, dropped = prompts.fit(msgs, 1000)
    assert out[0]["role"] == "system" and out[1]["role"] == "user" and out[-1] == turns[-1]
    assert dropped > 0 and sum(prompts.message_tokens(m) for m in out) <= 1000
    assert prompts.fit(msgs, 10**6) == (msgs, 0)


def test_an_image_counts():
    m = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}
    assert prompts.message_tokens(m) >= prompts.IMAGE_TOKENS


def test_one_huge_last_question_is_still_sent():
    msgs = [{"role": "user", "content": "x" * 100000}]
    assert prompts.fit(msgs, 100) == (msgs, 0)


def test_every_system_message_is_kept():
    msgs = [{"role": "system", "content": "a"}, {"role": "user", "content": "x" * 4000},
            {"role": "system", "content": "b"}, {"role": "user", "content": "y"}]
    out, dropped = prompts.fit(msgs, 200, keep_last=1)
    assert [m["content"] for m in out if m["role"] == "system"] == ["a", "b"] and dropped == 1


def test_hearths_prompt_tells_an_uncensored_model_so_and_a_persons_own_is_theirs():
    from hearth_client import prompts
    assert prompts.UNCENSORED.strip() not in prompts.default_system("")
    assert prompts.UNCENSORED.strip() in prompts.default_system("", uncensored=True)
    assert prompts.default_system("Be terse.", uncensored=True) == "Be terse."  # what they wrote, as they wrote it
    assert prompts.default_system("none", uncensored=True) is None


def test_the_window_and_hearth_chat_say_it_alike():
    from hearth_client import prompts
    from pathlib import Path
    import re
    block = lambda text: re.search(r'UNCENSORED = """.*?"""', text, re.S).group(0)  # noqa: E731
    engine = (Path(prompts.__file__).parents[3] / "hearth" / "src" / "hearth" / "prompts.py").read_text()
    assert block(engine) == block(Path(prompts.__file__).read_text())
