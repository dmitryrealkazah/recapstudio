from pathlib import Path

from backend.ipc import audit_commands
from backend.project import Draft, create_project


# @verifies REQ-AUDIT-004
# @verifies REQ-AUDIT-005
def test_report_identity_includes_source_version_and_both_profiles(
    tmp_path: Path,
) -> None:
    project = create_project(tmp_path / "Проект", Draft("Серия", 5))
    source = {"transcriptId": "t1", "dialogueId": "d1", "mode": "dialogue"}
    target = {
        "baseUrl": "http://localhost:9000/v1",
        "model": "qwen4",
        "context": 65536,
        "reasoning": "low",
    }

    def key(**fields: object) -> str:
        return audit_commands.selection(project, {**source, **fields}).key

    assert key() == key(models={}, auditModels={})
    external = key(auditModels={"audit": target})
    assert external == key(auditModels={"audit": dict(reversed(list(target.items())))})
    variants = [
        key(mode="multimodal", auditKind="contradictions"),
        key(
            mode="multimodal",
            auditKind="contradictions",
            auditModels={"events": target},
        ),
        key(
            mode="multimodal", auditKind="contradictions", auditModels={"audit": target}
        ),
        key(mode="characters", auditKind="contradictions"),
        key(),
        key(dialogueId="d2"),
        key(transcriptId="t2"),
        key(mode="multimodal"),
        key(models={"events": target}),
        key(models={"draft": target}),
        external,
        key(models={"events": target}, auditModels={"audit": target}),
        key(auditModels={"audit": dict(target, context=32768)}),
        key(auditModels={"audit": dict(target, reasoning="off")}),
        key(auditModels={"audit": dict(target, model="other")}),
    ]
    assert len(set(variants)) == len(variants)
