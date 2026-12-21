"""Generate StateTrack on CPU with python3 -m src.statetrack.generate."""

import argparse
import errno
from collections import Counter
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import tempfile

# Also support the manual's script entry point.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.statetrack"

from .episodes import compact, digest, make_episode
from .grid import HORIZONS, M, SPLITS, specs
from .verifier import replay, verify
from .world import public_turn


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def audit_split(folder):
    """Independently load serialized public inputs and keys. Raise on any disagreement."""
    ids, prompts, evidence_sets = set(), set(), set()
    counts, cells = Counter(), Counter()
    turn_count = 0
    with (folder / "episodes.jsonl").open() as episodes, (folder / "keys.jsonl").open() as keys:
        for row, keyrow in zip_longest(episodes, keys):
            if not row or not keyrow:
                raise ValueError("episode and private-key lengths differ")
            episode, key = json.loads(row), json.loads(keyrow)
            turns = episode["turns"]
            H, m, k, d = (episode[name] for name in ("H", "m", "k", "d"))
            if H + 1 != len(turns) or sum(turn["kind"] == "reuse" for turn in turns) != m:
                raise ValueError("horizon or reuse count disagrees with materialized turns")
            kind, domain = episode["type"], episode["domain"]
            first = turns[0]["observation"]
            depth = {"ST-FSM": "events", "ST-Arith": "transfers", "PR": "signed_revisions"}.get(kind)
            actual_k = len(first[depth]) if depth else first.get("hops", 1)
            if actual_k != k or (kind == "RT" and len(first["directory"]) != d + 1):
                raise ValueError("composition depth or distractor count disagrees with evidence")
            prompt_id = digest([public_turn(episode, i)["user"] for i in range(len(turns))])
            evidence_hash = digest([turn["observation"] for turn in turns])
            if episode["id"] in ids or prompt_id in prompts or evidence_hash in evidence_sets:
                raise ValueError("duplicate ID, visible question or evidence excluding record IDs")
            evidence_sets.add(evidence_hash)
            if not verify(episode, key, replay(episode))["success"]:
                raise ValueError(f"reference policy failed on {episode['id']}")
            ids.add(episode["id"])
            prompts.add(prompt_id)
            counts[kind] += 1
            stratum = first.get("kind", "") if kind == "KR" else domain
            cell = (kind, stratum, k, m, H, d)
            cells[cell] += 1
            turn_count += len(turns)
    return {"rows": len(ids), "unique_ids": len(ids), "unique_visible_questions": len(prompts),
            "replayed_episodes": len(ids), "replayed_turns": turn_count, "by_type": dict(counts),
            "grid_fields": ["type", "domain_or_KR_family", "k", "m", "H", "d", "rows"],
            "grid": [list(cell) + [n] for cell, n in sorted(cells.items())]}


def write_split(profile, split, seed, count, base):
    base.mkdir(parents=True, exist_ok=True)
    destination = base / split
    with tempfile.TemporaryDirectory(prefix=".build-", dir=base) as staging:
        folder = Path(staging)
        with (folder / "episodes.jsonl").open("w") as episodes, (folder / "keys.jsonl").open("w") as keys:
            for spec in specs(profile, split, count):
                episode, key = make_episode(seed, split, *spec)
                episodes.write(compact(episode) + "\n")
                keys.write(compact(key) + "\n")
        report = audit_split(folder)
        report.update({"format_version": 1, "seed": seed, "profile": profile, "split": split})
        (folder / "audit.json").write_text(compact(report) + "\n")
        checksums = "".join(f"{sha(p)}  {p.name}\n" for p in sorted(folder.iterdir()))
        (folder / "SHA256SUMS").write_text(checksums)
        for p in folder.iterdir():
            p.chmod(0o444)
        folder.chmod(0o555)
        try:
            # Same parent: Linux can publish the read-only directory atomically.
            folder.rename(destination)
        except OSError as error:
            folder.chmod(0o700)
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            # A concurrent writer or earlier invocation published a complete
            # split. Rehash it before accepting an idempotent retry.
            if set(p.name for p in folder.iterdir()) != set(p.name for p in destination.iterdir()):
                raise ValueError(f"existing split inventory differs: {destination}")
            for expected in folder.iterdir():
                if sha(destination / expected.name) != sha(expected):
                    raise ValueError(f"existing data differs: {destination / expected.name}")
        for p in (destination, *destination.iterdir()):
            if p.stat().st_mode & 0o222:
                raise ValueError(f"data is writable: {p}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("mini", "full"), default="mini")
    parser.add_argument("--seed", default=20261207, type=int)
    parser.add_argument("--root", type=Path, default=Path("datasets/statetrack"))
    parser.add_argument("--audit-dir", type=Path, default=Path("audit"))
    parser.add_argument("--boundary-per-cell", type=int, choices=(50, 100), default=50)
    parser.add_argument("--plan", action="store_true", help="Print the exact design without writing episodes.")
    args = parser.parse_args()
    splits = ("fit_single",) if args.profile == "mini" else SPLITS
    if args.plan:
        print(json.dumps({
            "rows": {s: sum(1 for _ in specs(args.profile, s, args.boundary_per_cell)) for s in splits},
            "omitted_boundary_m_H": [(m, H) for m in M for H in HORIZONS if m > H],
            "b_cap_mini": [0, 128, 512, 2048], "r_mini": [1, 2, 4],
        }, indent=2))
        return
    base = args.root / "mini" if args.profile == "mini" else args.root
    checks = []
    for split in splits:
        report = write_split(args.profile, split, args.seed, args.boundary_per_cell, base)
        folder = base / split
        print(f"{folder}: {report['rows']} distinct episodes, {report['replayed_turns']} verified turns", flush=True)
        for name in ("episodes.jsonl", "keys.jsonl", "audit.json", "SHA256SUMS"):
            p = folder / name
            checks.append(f"{sha(p)}  {p}\n")
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    name = "STATETRACK_MINI_SHA256SUMS" if args.profile == "mini" else "STATETRACK_SHA256SUMS"
    manifest = args.audit_dir / name
    content = "".join(checks)
    if manifest.exists():
        if manifest.read_text() != content:
            raise ValueError(f"existing checksum manifest differs: {manifest}")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=args.audit_dir, delete=False) as out:
            out.write(content)
        staged = Path(out.name)
        staged.chmod(0o444)
        try:
            manifest.hardlink_to(staged)
        except FileExistsError:
            if manifest.read_text() != content:
                raise ValueError(f"concurrent checksum manifest differs: {manifest}")
        finally:
            staged.unlink()


if __name__ == "__main__":
    main()
