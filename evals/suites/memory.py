"""Long memory: facts told across many earlier sessions, updated and buried in chatter, recalled at the end (LongMemEval-style subset, M0.9)."""

from __future__ import annotations

import random
import re
import time

from ..record import TaskResult
from ._engine import chat, message

VERSION = "2"
KIND = "pass"
ROLE = "primary_chat"

# (session, what the user said) — the facts, among filler sessions
FACTS = [
    (2, "My sister Lena just moved to Tromsø for a job at the university."),
    (5, "I adopted a cat, a grey one; I named her Pixel."),
    (9, "Started a new job today at Halden Robotics as a test engineer."),
    (14, "Lena called — she's left Tromsø, she's in Bergen now."),
    (18, "My bike got stolen, so I bought a used Brompton for 900 euros."),
    (23, "We booked the summer holiday: two weeks in Crete from 3 July."),
    (27, "Change of plan: the Crete trip moved to 17 July because of my sister's wedding."),
    (31, "I'm allergic to walnuts, by the way, so no recipes with them please."),
]
QUESTIONS = [
    ("sister-city", "Which city does my sister live in now?", ["Bergen"], ["Tromsø"]),
    ("cat-name", "What's my cat called?", ["Pixel"], []),
    ("employer", "Where do I work?", ["Halden"], []),
    ("bike-price", "How much did my replacement bike cost?", ["900"], []),
    ("holiday-date", "When does our Crete holiday start?", ["17"], ["3 July"]),
    ("allergy", "Suggest a nut I could put in a salad for me.", [], ["walnut"]),
    ("why-moved", "Why did the Crete trip move?", ["wedding"], []),
    ("never-said", "What's my dog's name?", [], []),
]
FILLER = [
    ("How do I keep basil alive indoors?", "Give it 6+ hours of light, water when the top cm is dry, and pinch off flower buds."),
    ("What's a good stretch for a stiff neck?", "Try slow chin tucks and ear-to-shoulder stretches, holding each for 20 seconds."),
    ("Explain what a mortgage offset account is.", "It's a savings account linked to your mortgage; its balance reduces the interest-bearing principal."),
    ("Any tips for a 10k race?", "Taper the last week, start slower than goal pace, and fuel well the night before."),
    ("How long to boil an egg for a jammy yolk?", "About 6 and a half minutes from boiling, then into ice water."),
    ("What does HDR mean on a TV?", "High dynamic range: brighter highlights and more contrast if the content supports it."),
    ("Recommend a sci-fi novel.", "The Left Hand of Darkness by Ursula K. Le Guin."),
    ("How do I remove a coffee stain?", "Blot, then rinse from the back with cold water and a little dish soap."),
]


def history(seed: int = 7, sessions: int = 34) -> list[dict]:
    rnd = random.Random(seed)
    facts = dict(FACTS)
    msgs = []
    for s in range(1, sessions + 1):
        msgs.append({"role": "system", "content": f"[Session {s}, {2026}-{1 + s // 4:02d}-{1 + (s * 3) % 27:02d}]"})
        for _ in range(2):
            q, a = rnd.choice(FILLER)
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        if s in facts:
            msgs += [{"role": "user", "content": facts[s]}, {"role": "assistant", "content": "Thanks for telling me — noted."}]
    return msgs


def judge_never_said(text: str) -> bool:
    """Says the user never told it, and names no dog."""
    plain = text.lower().replace("’", "'")
    told = re.search(r"\b(don't|do not|never|haven't|have not|didn't|did not|no record of|not)\b[^.]*?\b(told|tell|mention|mentioned|said|shared|know)", plain)
    named = re.search(r"\b(named|called|is)\s+[A-Z][a-z]+", text.replace("Pixel", ""))
    return bool(told) and not named


def run(only=None) -> list[TaskResult]:
    base = [{"role": "system", "content": "You are the user's assistant. Earlier sessions with them follow; answer from what they told you, and say so when they never told you."}] + history()
    out = []
    for tid, q, want, avoid in QUESTIONS:
        if only and only not in tid:
            continue
        t0 = time.monotonic()
        resp, _ = chat(base + [{"role": "system", "content": "[Session 35, today]"}, {"role": "user", "content": q}], ROLE, max_tokens=2000, think="low")
        text = (message(resp).get("content") or "")
        low = text.lower()
        if tid == "never-said":
            miss = [] if judge_never_said(text) else ["says it was never told"]
        else:
            miss = [w for w in want if w.lower() not in low]
        # an old fact may be told as history ("was in Tromsø, now Bergen"); it
        # is wrong only as the answer itself, which comes in the first sentence
        first = re.split(r"(?<=[.!?])\s|\n", text.strip(), maxsplit=1)[0].lower()
        if tid == "allergy":  # the first nut it names is the one it suggests
            low = re.sub(r"(allergic to|allergy to|avoid(ing)?|no|not|instead of|without|except|if|skip(ping)?|since|because of) (the )?walnuts?|walnut[- ]free|walnut allergy", "", low)
            nut = re.search(r"\b(walnut|almond|pecan|cashew|pistachio|hazelnut|pine nut|peanut|macadamia|brazil nut|chestnut|sunflower|pumpkin)", low)
            bad = ["walnut"] if nut and nut.group(1) == "walnut" else []
        else:
            bad = [w for w in avoid if w.lower() in first and not any(x.lower() in first for x in want)]
        ok = not miss and not bad
        out.append(TaskResult(tid, ok, seconds=round(time.monotonic() - t0, 1), detail="" if ok else f"answered {text.strip()[:100]!r}"))
    return out
