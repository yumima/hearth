"""Text → speakable text. Each case is a number the read-aloud got wrong:
espeak (Kokoro's phonemizer) reads a decimal point as a pause and splits a
number at its thousands comma — "130,000" came out as "one hundred thirty,
zero zero zero"."""

from hearth.speech_text import int_words, normalize, number_words, respell, smooth_punctuation, year_words


def test_thousands_are_one_number():
    assert normalize("hired 130,000 workers") == "hired one hundred thirty thousand workers"
    assert normalize("hired 130,000 workers", british=True) == "hired one hundred and thirty thousand workers"


def test_decimals_say_point():
    assert normalize("rose 2.5%") == "rose two point five percent"
    assert normalize("closed at 7,592.40") == "closed at seven thousand five hundred ninety-two point four"
    assert normalize("down 0.35%") == "down zero point three five percent"


def test_money():
    assert normalize("$1,234.56") == "one thousand two hundred thirty-four dollars and fifty-six cents"
    assert normalize("$1.05") == "one dollar and five cents"
    assert normalize("$4.2B") == "four point two billion dollars"
    assert normalize("$3.1bn") == "three point one billion dollars"
    assert normalize("£2.5 million") == "two point five million pounds"
    assert normalize("€300m") == "three hundred million euros"


def test_bare_magnitudes_only_when_unambiguous():
    assert normalize("revenue 4.2B") == "revenue four point two billion"
    assert normalize("3M fell") == "3M fell"  # a company, not three million


def test_signs_ranges_and_bps():
    assert normalize("Gold +0.94%, oil -0.57%") == "Gold plus zero point nine four percent, oil minus zero point five seven percent"
    assert normalize("3-5% growth") == "three to five percent growth"
    assert normalize("widened 150 bps") == "widened one hundred fifty basis points"


def test_periods_years_dates_times():
    assert normalize("Q3 revenue") == "Q three revenue"
    assert normalize("In 2026") == "In twenty twenty-six"
    assert normalize("FY25 EPS") == "fiscal twenty twenty-five EPS"
    assert normalize("on 2026-11-12") == "on November twelfth, twenty twenty-six"
    assert normalize("on 2026-11-12", british=True) == "on the twelfth of November twenty twenty-six"
    assert normalize("at 10:30") == "at ten thirty"
    assert normalize("its 3rd fall") == "its third fall"


def test_shorthand():
    assert normalize("12% YoY") == "twelve percent year on year"
    assert normalize("vs. a year ago") == "versus a year ago"
    assert normalize("the S&P 500") == "the S and P five hundred"


def test_words():
    assert int_words(0) == "zero"
    assert int_words(1_000_005, british=True) == "one million and five"
    assert int_words(21) == "twenty-one"
    assert number_words("1,000") == "one thousand"
    assert year_words(2005) == "two thousand five"
    assert year_words(1905) == "nineteen oh five"
    assert year_words(2000) == "two thousand"


def test_names_respelled_as_said():
    # espeak read "Xi" Jinping as "Zai", Li as "Lie", BYD as "Bide"
    assert normalize("Xi Jinping met Li Qiang") == "Shee Jinping met Lee Chee-ahng"
    assert normalize("Xi's talks") == "Shee's talks"
    assert normalize("BYD and CATL rose") == "B Y D and See Eh Tee El rose"
    assert respell("He Lifeng and Wang Yi") == "Huh Lee-fung and Wahng Yee"
    # whole words, case as written: an English word or a numeral is untouched
    assert respell("He said XI is eleven; Lithium, Wangs, Xian") == "He said XI is eleven; Lithium, Wangs, Xian"


def test_names_respelled_are_phonemized_as_intended():
    # the respellings are only as good as what espeak makes of them
    tok = __import__("pytest").importorskip("kokoro_onnx.tokenizer").Tokenizer()
    for lang in ("en-us", "en-gb"):
        assert tok.phonemize(respell("Xi"), lang=lang) == "ʃˈiː"
        assert tok.phonemize(respell("Li"), lang=lang) == "lˈiː"
        assert tok.phonemize(respell("CATL"), lang=lang) == "sˈiː ˈeɪ tˈiː ˌɛl"
        assert "ˈaɪ" not in tok.phonemize(respell("Xiaomi Qiang Liu Xiamen"), lang=lang)
        # joined by a hyphen it came out "Trump-Zai"
        assert "ʃˈiː" in tok.phonemize(normalize("the Trump-Xi summit"), lang=lang)


def test_a_hyphen_or_dash_ends_the_name():
    assert respell("Trump-Xi talks, a Xi-led push, Biden/Xi, Trump–Xi") == \
        "Trump-Shee talks, a Shee-led push, Biden/Shee, Trump–Shee"
    # a hyphenated word that is not the name is its own entry, and wins
    assert respell("Li-ion cells; Li said") == "lithium-ion cells; Lee said"
    assert respell("Li-Ion, Li-ions, Li-polymer, Li-S cells") == "lithium-ion, Li-ions, Li-polymer, Li-S cells"
    # one pass: a respelling is not respelled again ("Lee-fung" holds no name)
    assert respell("He Lifeng") == "Huh Lee-fung"


def test_owner_pronunciations_file(tmp_path):
    from hearth import speech_text

    f = speech_text.pronunciations_path()  # conftest: a fresh folder per test
    assert respell("Ma Huateng and Xi") == "Ma Huateng and Shee"
    f.write_text("# names the voice gets wrong\nHuateng = Hwah-tung\nXi = See  # override\nbroken line\n= x\n",
                 encoding="utf-8")
    assert respell("Ma Huateng and Trump-Xi") == "Ma Hwah-tung and Trump-See"
    # read again when it changes, and gone when it is
    f.write_text("Huateng = Hwah-tung-tung\n", encoding="utf-8")
    assert respell("Huateng, Xi") == "Hwah-tung-tung, Shee"
    # Notepad's byte-order mark; '#' inside a word is not a comment
    f.write_text("\ufeffHuateng = Hwah\nC# = see sharp # a language\n", encoding="utf-8")
    assert respell("Huateng in C#") == "Hwah in see sharp"
    f.unlink()
    assert respell("Huateng, Xi") == "Huateng, Shee"


def test_label_colon_and_dashes_read_as_commas():
    # "Overall read:" was read as its own sentence: falling pitch, long stop
    assert normalize("Overall read: Mixed — equities rose") == "Overall read, Mixed, equities rose"
    assert smooth_punctuation("Trump - who disputed it -- said") == "Trump, who disputed it, said"
    assert smooth_punctuation("Putin—who disputed") == "Putin, who disputed"
    assert smooth_punctuation("Mixed, — rates") == "Mixed, rates"
    # kept: a colon ending the line, a time, a hyphenated word, a number range
    assert normalize("Top stories:") == "Top stories:"
    assert smooth_punctuation("at 10:30, one-on-one, 2–3") == "at 10:30, one-on-one, 2–3"
    assert normalize("up 2–3%") == "up two to three percent"
    # after a bracket or a quote too
    assert normalize("Apple (AAPL): shares rose") == "Apple (AAPL), shares rose"
    assert normalize('"Fed": rates') == '"Fed", rates'
    # a bullet's dash at the start of a line is not between anything (Piper
    # normalizes the whole text, indents included)
    assert normalize("Notes:\n  - first item\n  - second") == "Notes:\n - first item\n - second"


def test_a_spaced_range_keeps_its_to():
    # the dash rule would make "2023 – 2024" two items
    assert normalize("rose 2023 – 2024") == "rose twenty twenty-three to twenty twenty-four"
    assert normalize("$5 - $6 range") == "five dollars to six dollars range"
    assert normalize("10 – 12 seats") == "ten to twelve seats"
    assert normalize("Monday - Friday") == "Monday to Friday"
    # left as they were: a fiscal span, a form name, an unspaced pair
    assert normalize("the 10-K") == "the ten-K"
    assert normalize("pages 3-4") == "pages three-four"


def test_hyphenated_words_respelled_as_said():
    # "Xi-led" is led by Xi; "Li-ion" is lithium, not the name
    assert normalize("Li-ion batteries") == "lithium-ion batteries"
    assert normalize("Xi-led talks") == "Shee-led talks"
