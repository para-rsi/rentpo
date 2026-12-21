"""Read a sealed split, check its local manifest, replay it, and fingerprint the candidate view."""

import argparse
import hashlib
import json
from pathlib import Path

from .episodes import compact, digest
from .generate import audit_split, sha
from .world import public_turn


def inspect(folder):
    data_files = ("audit.json", "episodes.jsonl", "keys.jsonl")
    expected = "".join(f"{sha(folder / name)}  {name}\n" for name in data_files)
    if (folder / "SHA256SUMS").read_text() != expected:
        raise ValueError("sealed SHA256SUMS mismatch")
    if any(p.stat().st_mode & 0o222 for p in (folder, *folder.iterdir())):
        raise ValueError("sealed split contains writable data")
    result = audit_split(folder)
    recorded = json.loads((folder / "audit.json").read_text())
    if any(recorded.get(field) != value for field, value in result.items()):
        raise ValueError("independent replay disagrees with audit.json")

    fingerprint = hashlib.sha256()
    evidence = set()
    with (folder / "episodes.jsonl").open() as source:
        for row in source:
            episode = json.loads(row)
            transcript = [public_turn(episode, t) for t in range(len(episode["turns"]))]
            fingerprint.update((compact(transcript) + "\n").encode())
            evidence.add(digest([turn["observation"] for turn in episode["turns"]]))
    return {"rows": result["rows"], "replayed_turns": result["replayed_turns"],
            "unique_ids": result["unique_ids"], "unique_visible_questions": result["unique_visible_questions"],
            "unique_evidence_excluding_record_ids": len(evidence), "cells": len(result["grid"]),
            "candidate_messages_sha256": fingerprint.hexdigest(), "by_type": result["by_type"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(inspect(parser.parse_args().folder), indent=2, sort_keys=True))
