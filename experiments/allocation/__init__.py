"""Контрольные входы S04 для T07, без медиа и решателя."""

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from backend.contracts import (
    Candidate,
    Frames,
    Image,
    Match,
    Phrase,
    Selection,
    Sequence,
    VoiceInterval,
    VoiceTrack,
)
from backend.edit.variants import PhraseVariants, prepare_variants

type Rows = tuple[PhraseVariants, ...]
type Cut = tuple[str, int, int]  # ID кандидата и исходные границы.
type Plan = tuple[tuple[Cut, ...], ...]


@dataclass(frozen=True)
class Part:
    id: str
    left: int
    right: int
    core: tuple[int, int] | None = None
    shot: str = ""
    uncertain: bool = False
    role: Literal["direct", "reaction", "context"] = "direct"
    background: bool = False


@dataclass(frozen=True)
class Row:
    duration: int
    anchor: int
    parts: tuple[Part, ...]
    sequence: tuple[str, ...] = ()


def prepare(*rows: Row) -> Rows:
    phrases, intervals = [], []
    candidates, selections = {}, {}
    sample = 0
    for i, row in enumerate(rows, 1):
        pid = str(i)
        phrases.append(Phrase(pid, i, pid, row.anchor * 40, Path("voice.wav")))
        end = sample + row.duration * 1920
        intervals.append(VoiceInterval(pid, sample, end))
        sample = end
        shots, matches = [], []
        for p in row.parts:
            bounds = Frames(p.left, p.right)
            core = Frames(*p.core) if p.core else bounds
            images = tuple(
                Image(f"{p.id}:{f}", f, "") for f in sorted({core.start, core.end - 1})
            )
            shots.append(Candidate(p.id, p.shot or p.id, bounds, images))
            if not p.background:
                matches.append(
                    Match(
                        p.id,
                        core,
                        p.role,
                        "uncertain" if p.uncertain else "supported",
                        "контроль",
                    )
                )
        candidates[pid] = tuple(shots)
        orders = (Sequence(row.sequence, "контроль"),) if row.sequence else ()
        selections[pid] = Selection(tuple(matches), orders)
    return prepare_variants(
        phrases=tuple(phrases),
        voice=VoiceTrack(Path("voice.wav"), 48000, tuple(intervals)),
        timeline_fps=Fraction(25),
        candidates=candidates,
        selections=selections,
    )


def chain(n: int) -> tuple[Rows, Plan]:
    def shot(i: int) -> Part:
        start = 102 * i
        return Part(str(i), start, start + 102, (start + 2, start + 100))

    rows = [Row(100, 102 * i + 51, (shot(i), shot(i + 1))) for i in range(n - 1)]
    rows.append(Row(100, 51, (shot(0),)))
    expected = tuple(((str(i), 102 * i, 102 * i + 100),) for i in range(1, n))
    return prepare(*rows), expected + ((("0", 1, 101),),)


def cases() -> Iterator[tuple[str, Rows, Plan]]:
    a, b, c = Part("A", 0, 100), Part("B", 100, 200), Part("C", 200, 300)
    x, y, z = (("A", 0, 100),), (("B", 100, 200),), (("C", 200, 300),)
    either, only = Row(100, 50, (a, b)), Row(100, 50, (a,))
    yield "AB", prepare(either, only), (y, x)
    yield "BA", prepare(only, either), (x, y)
    yield "distant", prepare(either, Row(100, 250, (c,)), only), (y, z, x)
    yield "chain", *chain(4)
    uncertain = (
        Part("001:0", 6, 7, shot="5", uncertain=True, role="reaction"),
        Part("002:0", 7, 9, (7, 8), shot="5", uncertain=True, role="context"),
        Part("003:0", 5, 9, (8, 9), shot="5", uncertain=True, role="context"),
    )
    yield (
        "presolve",
        prepare(
            Row(2, 2, (uncertain[0],)),
            Row(4, 2, (uncertain[1],)),
            Row(5, 7, (uncertain[2],)),
        ),
        ((), (), (("003:0", 5, 9),)),
    )
    overlap = Row(100, 100, (Part("X", 50, 150, shot="A"),))
    alternative = Row(100, 50, (a, c))
    yield "overlap", prepare(alternative, overlap), (z, (("X", 50, 150),))
    first = Part("P", 0, 6, (1, 3), shot="S", uncertain=True)
    second = Part("Q", 2, 8, (5, 7), shot="S")
    yield (
        "split",
        prepare(Row(5, 2, (first,)), Row(5, 6, (second,))),
        ((("P", 0, 3),), (("Q", 3, 8),)),
    )

    left = Part("L", 100, 175, shot="S")
    right = Part("R", 174, 226, (176, 224), shot="S")
    joined = ((("L", 100, 175),), (("R", 175, 225),))
    yield "join", prepare(Row(75, 138, (left,)), Row(50, 201, (right,))), joined
    yield (
        "gap",
        prepare(Row(76, 138, (left,)), Row(50, 201, (right,))),
        (
            joined[0],
            (("R", 176, 226),),
        ),
    )
    yield (
        "background",
        prepare(Row(100, 50, (Part("F", 0, 100, background=True),))),
        ((),),
    )

    long = Part("R", 100, 250, uncertain=True, role="reaction")
    yield "coverage", prepare(Row(150, 50, (a, long))), ((("R", 100, 250),),)
    reaction = Part("R", 100, 200, role="reaction")
    doubt = Part("D", 0, 100, uncertain=True)
    yield "identity", prepare(Row(100, 50, (doubt, reaction))), ((("R", 100, 200),),)
    yield "direct", prepare(Row(100, 150, (a, reaction))), (x,)
    late = Part("V", 20, 25, (23, 25))
    early = Part("U", 0, 5, (0, 2))
    reverse = Row(7, 1, (early, late), ("V", "U"))
    reversed_pair = ((("V", 20, 25), ("U", 0, 2)),)
    yield "reverse", prepare(reverse), reversed_pair
    indirect = Part("I", 6, 13, role="reaction")
    yield (
        "direct_pair",
        prepare(Row(7, 1, (early, late, indirect), reverse.sequence)),
        reversed_pair,
    )
    single = Part("W", 30, 37)
    yield (
        "single",
        prepare(Row(7, 10, (early, late, single), reverse.sequence)),
        ((("W", 30, 37),),),
    )
    yield "anchor", prepare(Row(4, 5, (Part("M", 0, 10, (4, 6)),))), ((("M", 3, 7),),)
