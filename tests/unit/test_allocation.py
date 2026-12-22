from dataclasses import replace
from fractions import Fraction

import pytest
from ortools.sat.python import cp_model as cp

from backend.contracts import Frames, Issue
from backend.edit.allocation import allocate
from experiments.allocation import Part, Row, prepare


# @verifies REQ-EDIT-004
# @verifies REQ-EDIT-007
def test_coordinate_conflict_without_shared_ids() -> None:
    rows = prepare(
        Row(4, 2, (Part("A", 0, 4), Part("B", 8, 12))),
        Row(4, 5, (Part("X", 3, 7),)),
    )
    assert [p.source for p in allocate(rows, Fraction(25)).placements] == [
        Frames(8, 12),
        Frames(3, 7),
    ]


# @verifies REQ-SEL-007
# @verifies REQ-EDIT-006
def test_coverage_before_identity_before_direct() -> None:
    direct = Part("D", 0, 100)
    reaction = Part("R", 100, 250, uncertain=True, role="reaction")
    long = allocate(prepare(Row(150, 50, (direct, reaction))), Fraction(25))
    assert long.placements[0].candidate_id == "R"
    assert long.issues == (Issue("identity", "1", Frames(0, 150), "контроль"),)
    short = allocate(
        prepare(
            Row(
                100,
                50,
                (
                    replace(direct, uncertain=True),
                    replace(reaction, uncertain=False, core=(150, 151)),
                ),
            )
        ),
        Fraction(25),
    )
    assert short.placements[0].candidate_id == "R"
    assert not short.issues


# @verifies REQ-EDIT-005
def test_gap_causes_and_partial_conflict() -> None:
    rows = prepare(
        Row(1, 0, (Part("B", 0, 1, background=True),)),
        Row(1, 0, (Part("L", 0, 2),)),
        Row(3, 0, (Part("S", 0, 2),)),
        Row(4, 4, (Part("D", 2, 6, (2, 3), uncertain=True),)),
        Row(2, 5, (Part("X", 4, 6),)),
    )
    result = allocate(rows, Fraction(25))
    assert result.issues == (
        Issue("gap", "1", Frames(0, 1), "Нет смыслового совпадения"),
        Issue("gap", "2", Frames(1, 2), "Подходящие моменты не помещаются целиком"),
        Issue("gap", "3", Frames(4, 5), "Не хватает длины подходящих фрагментов"),
        Issue("identity", "4", Frames(5, 7), "контроль"),
        Issue("gap", "4", Frames(7, 9), "Конфликт с другой репликой"),
    )
    assert result.placements[-1].timeline == Frames(9, 11)


# @verifies REQ-EDIT-008
# @verifies REQ-EDIT-009
def test_direct_single_or_reverse_pair() -> None:
    pair = (Part("A", 0, 2), Part("B", 20, 22))
    rows = prepare(
        Row(4, 11, pair, ("B", "A")),
        Row(4, 11, (Part("D", 2, 4), Part("E", 18, 20), Part("C", 30, 34)), ("E", "D")),
    )
    result = allocate(rows, Fraction(25))
    assert [(p.candidate_id, p.timeline) for p in result.placements] == [
        ("B", Frames(0, 2)),
        ("A", Frames(2, 4)),
        ("C", Frames(4, 8)),
    ]


def test_no_join_across_other_group() -> None:
    rows = prepare(
        Row(2, 1, (Part("L", 0, 2, shot="S"),)),
        Row(1, 10, (Part("M", 10, 11),)),
        Row(2, 4, (Part("R", 1, 5, (3, 4), shot="S"),)),
    )
    assert allocate(rows, Fraction(25)).placements[-1].source == Frames(3, 5)


def test_exact_film_anchor() -> None:
    (row,) = prepare(Row(3, 0, (Part("P", 1013, 1017, (1014, 1016)),)))
    # 1014,999984 кадра в фильме, но 1015,000999… при подмене частоты.
    rows = (replace(row, anchor_ms=42334),)
    assert allocate(rows, Fraction(2997, 125)).placements[0].source == Frames(
        1013, 1016
    )
    assert allocate(rows, Fraction(24000, 1001)).placements[0].source == Frames(
        1014, 1017
    )


def test_ties_csv_then_id_then_source() -> None:
    a, b = Part("A", 6, 8), Part("B", 0, 2)
    for parts in ((a, b), (b, a)):
        rows = prepare(
            Row(2, 4, parts),
            Row(2, 4, parts),
            Row(2, 4, parts),
            Row(3, 12, (Part("P", 10, 14, (11, 13)),)),
        )
        result = allocate(rows, Fraction(25))
        assert [(p.phrase_id, p.candidate_id, p.source) for p in result.placements] == [
            ("1", "A", Frames(6, 8)),
            ("2", "B", Frames(0, 2)),
            ("4", "P", Frames(10, 13)),
        ]


@pytest.mark.parametrize(
    "status", [cp.FEASIBLE, cp.INFEASIBLE, cp.UNKNOWN, cp.MODEL_INVALID]
)
def test_solver_failure_is_not_a_gap(
    monkeypatch: pytest.MonkeyPatch, status: cp.CpSolverStatus
) -> None:
    def fail(solver: cp.CpSolver, model: cp.CpModel) -> cp.CpSolverStatus:
        assert not solver.parameters.cp_model_presolve
        return status

    monkeypatch.setattr(cp.CpSolver, "solve", fail)
    with pytest.raises(RuntimeError, match=status.name):
        allocate(prepare(Row(1, 1, (Part("A", 0, 1),))), Fraction(25))
