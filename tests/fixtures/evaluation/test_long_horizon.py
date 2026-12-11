"""Check project replay scoring and the Recall dream path without a live model."""
import json
from pathlib import Path
import sys
import tempfile

from long_horizon import ARMS, EVIDENCE_BYTES, FIXTURES, journal_record, project_grade, public_grade, restore_maintenance, run


def main(recall):
    cases = {case["question"]: case for case in json.loads((FIXTURES / "project-replay.json").read_text())}

    def reader(_system, payload):
        if "session" in payload:
            assert set(payload) == {"session"}
            # Broken provider output must not create a usable dream.
            if "temporary workaround" in payload["session"]:
                reply = None
            else:
                reply = {"content": payload["session"], "rationale": "Retain the outcome."}
        else:
            case = cases[payload["question"]]
            reply = {"answer": ";".join(action for action, _ in case["stages"]),
                     "citations": list(payload["evidence"])}
        return reply, {"input": 2, "output": 1, "usd": None, "ms": 1}

    for case in cases.values():
        actions = [action for action, _ in case["stages"]]
        reverse = project_grade(case, ";".join([case["dead_end"], *reversed(actions)]), [])
        assert not reverse["correct"] and reverse["repeated_dead_ends"] == 1
        assert not project_grade(case, ";".join(actions), ["session-1"])["grounded"]
    assert public_grade({"answer": "B"}, r"\boxed{B}")
    assert not public_grade({"answer": "B"}, "A or B")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "progress.jsonl"
        with path.open("w") as journal:
            def emit(record):
                journal_record(journal, record)
                assert json.loads(path.read_text().splitlines()[-1]) == record

            (suite, report), = run(recall, None, reader, 2, None, emit)
        recorded = [json.loads(line) for line in path.read_text().splitlines()]
        for case in cases.values():
            entries = [row for row in recorded if row["batch"] == case["id"]]
            assert [row["kind"] for row in entries] == [
                "checkpoint_started", "maintenance", "maintenance", "maintenance",
                "checkpoint_completed", "answer",
            ]
            assert entries[-1]["arms"] == next(row["arms"] for row in report["answers"] if row["id"] == case["id"])
        history = [("e1", "2000-01-01", "original evidence")]
        with path.open("w") as journal:
            journal_record(journal, {"kind": "result", "suite": "public", "dataset_revision": "pinned"})
            try:
                restore_maintenance(path, history, "pinned")
            except ValueError as error:
                assert "completed public maintenance" in str(error)
            else:
                raise AssertionError("incomplete journal was accepted")
            stats = {"valid": True, "input": 3, "output": 1, "usd": None}
            journal_record(journal, {"kind": "maintenance", "batch": "public", "id": "e1",
                                     "notes": {"summary": "saved summary", "dream": "saved dream"},
                                     "summary": stats, "dream": stats})
        original, derived, usage = restore_maintenance(path, history, "pinned")
        assert original["e1"].endswith("original evidence")
        assert derived["dream"]["e1"] == "saved dream" and usage["summary"] == [stats]
        try:
            restore_maintenance(path, history, "different")
        except ValueError as error:
            assert "dataset revision" in str(error)
        else:
            raise AssertionError("wrong dataset revision was accepted")
    assert suite == "project"
    assert all(report["summary"][arm]["grounded"] == len(cases) for arm in ARMS)
    assert report["summary"]["dream"]["maintenance_failures"] == 1
    assert report["summary"]["archive"]["maintenance_calls"] == 0
    assert all(arm["evidence_bytes"] <= EVIDENCE_BYTES for row in report["answers"] for arm in row["arms"].values())


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
