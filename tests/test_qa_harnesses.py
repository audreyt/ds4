# not Bend: regression tests for ds4's upstream Python QA harness scripts (recheck_ledger.py and generate_long_context_story_prompt.py).
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECHECK = ROOT / "tests" / "qwen4_agent_qa" / "recheck_ledger.py"
STORY_GEN = ROOT / "tests" / "generate_long_context_story_prompt.py"
STORY_FIXTURE = ROOT / "tests" / "long_context_story_prompt.txt"

VALID_STOCKCTL = """\
import json
import sys
from pathlib import Path

def main():
    if len(sys.argv) != 4 or sys.argv[1] != "at":
        sys.exit(2)
    path = Path(sys.argv[2])
    cutoff = int(sys.argv[3])
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen_ids = {}
    stock = {}
    snap = {}
    for idx, row in enumerate(rows):
        if idx == cutoff:
            snap = dict(stock)
        rid = row.get("id")
        if rid is not None:
            if rid in seen_ids:
                if seen_ids[rid] != row:
                    sys.exit(1)
                continue
            seen_ids[rid] = row
        if "item" in row:
            item = row["item"]
            stock[item] = stock.get(item, 0) + int(row["delta"])
            if stock[item] < 0:
                sys.exit(1)
        else:
            src, dst, qty = row["src"], row["dst"], int(row["qty"])
            stock[src] = stock.get(src, 0) - qty
            if stock[src] < 0:
                sys.exit(1)
            stock[dst] = stock.get(dst, 0) + qty
    if cutoff >= len(rows):
        snap = dict(stock)
    print(json.dumps(snap))

if __name__ == "__main__":
    main()
"""

DROP_ZERO_STOCKCTL = VALID_STOCKCTL.replace(
    "    print(json.dumps(snap))",
    "    print(json.dumps({k: v for k, v in snap.items() if v != 0}))",
)


def test_recheck_ledger() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty"
        empty.mkdir()
        r = subprocess.run([sys.executable, "-B", str(RECHECK), str(empty)], capture_output=True, text=True)
        assert r.returncode != 0, f"expected non-zero on empty dir, got {r.returncode}"
        assert r.stdout.strip() == "", f"expected no false-positive JSON on missing stockctl.py, got: {r.stdout}"
        assert "missing" in r.stderr.lower(), f"expected clear missing-file error, got: {r.stderr}"

        good = Path(tmp) / "good"
        good.mkdir()
        (good / "stockctl.py").write_text(VALID_STOCKCTL, encoding="utf-8")
        r = subprocess.run([sys.executable, "-B", str(RECHECK), str(good)], capture_output=True, text=True)
        assert r.returncode == 0, f"expected 0 on valid stockctl.py, got {r.returncode}: {r.stderr}"
        parsed = json.loads(r.stdout)
        assert len(parsed) == 9 and all(parsed.values()), f"expected 9/9 true, got {parsed}"

        bad = Path(tmp) / "bad"
        bad.mkdir()
        (bad / "stockctl.py").write_text(DROP_ZERO_STOCKCTL, encoding="utf-8")
        r = subprocess.run([sys.executable, "-B", str(RECHECK), str(bad)], capture_output=True, text=True)
        assert r.returncode != 0, "expected failure when zero balance tea:0 is dropped"
        parsed_bad = json.loads(r.stdout)
        assert parsed_bad["valid replay, cutoff 999"] is False
        assert parsed_bad["conflict, cutoff 999"] is True
        assert parsed_bad["overdraft, cutoff 999"] is True


def test_story_generator() -> None:
    spec = importlib.util.spec_from_file_location("story_gen", STORY_GEN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    base_story = mod.make_story()
    rendered = (
        mod.BOS
        + "You are a careful assistant. Read the story, remember the assignments, "
        + "and answer the final task exactly."
        + mod.USER
        + base_story
        + mod.ASSISTANT
        + "</think>"
    )
    assert rendered == STORY_FIXTURE.read_text(encoding="utf-8"), "default 16-fact output drifted from checked-in fixture"

    orig_facts = list(getattr(mod, "FACTS"))
    try:
        setattr(mod, "FACTS", orig_facts + [("Quinn", "forty-one", 41)])
        story17 = mod.make_story()
        assert "Quinn was assigned the number forty-one." in story17

        setattr(mod, "FACTS", orig_facts + [("Quinn", "forty-one", 41), ("Ruth", "sixty-two", 62)])
        try:
            mod.make_story()
        except ValueError as exc:
            assert "190" in str(exc) or "194" in str(exc)
        else:
            raise AssertionError("expected ValueError when 18th fact overflows 190 scenes")
    finally:
        setattr(mod, "FACTS", orig_facts)


if __name__ == "__main__":
    test_recheck_ledger()
    test_story_generator()
    print("ds4 qa harness tests passed")
