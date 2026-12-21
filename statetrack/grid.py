"""Enumerator shared by the dry-run plan and the data generator."""

from itertools import product

from .facts import CATALOG
from .world import ID_DOMAINS

MINI_K = (1, 4, 16, 64)
FULL_K = (1, 2, 4, 8, 16, 32, 64)
M = (0, 1, 2, 4)
HORIZONS = (1, 2, 4, 8, 16)
DISTRACTORS = (2, 8, 32)
FSM = ("Inventory", "FileSys", "Calendar")
HISTORY_CELLS = [(m, H) for m, H in product(M, HORIZONS) if m <= H]
KEY_TYPES = ("ST-FSM", "ST-Arith", "PR")
SPLITS = ("fit_single", "boundary_multi", "ood_test", "train_rl")


def fit_specs(profile):
    # A full cell has 200 records. Pool CB/RT across four ID domains and
    # KR across four equally sized fact families. Mini strata have 50 each.
    for k in MINI_K if profile == "mini" else FULL_K:
        for kind, domains in (("ST-FSM", FSM), ("ST-Arith", ("Ledger",)), ("CB", ID_DOMAINS)):
            for domain in domains:
                count = 50 if profile == "mini" or kind == "CB" else 200
                for i in range(count):
                    yield domain, kind, k, 0, 0, i, 0, ""
    for i in range(50):
        for n, subject in enumerate(CATALOG):
            yield ID_DOMAINS[(i + n) % 4], "KR", 1, 0, 0, i, 0, subject
    for domain, d, i in product(ID_DOMAINS, DISTRACTORS, range(50)):
        yield domain, "RT", 1, 0, 0, i, d, ""


def multi_domain(kind, i):
    return FSM[i % len(FSM)] if kind == "ST-FSM" else "Ledger"


def specs(profile, split, boundary_per_cell):
    if split == "fit_single":
        yield from fit_specs(profile)
    elif split == "boundary_multi":
        for kind, k, (m, H), i in product(KEY_TYPES, FULL_K, HISTORY_CELLS, range(boundary_per_cell)):
            yield multi_domain(kind, i), kind, k, m, H, i, 0, ""
    else:
        # Round robin across the design (independent of key seed). The prefix
        # of this schedule already balances types and sweeps multiple horizons.
        ood = split == "ood_test"
        kinds = (*KEY_TYPES, "CB", "RT") if ood else (*KEY_TYPES, "CB", "RT", "KR")
        for i in range(2000 if ood else 20000):
            kind = kinds[i % len(kinds)]
            group = i // len(kinds)
            if kind == "KR" and group >= sum(len(facts) - 50 for facts in CATALOG.values()):
                # Each training fact appears once. Reassign further slots to
                # generated tasks so a new record ID cannot disguise a repeat.
                kind = (*KEY_TYPES, "CB", "RT")[group % 5]
            m, H = HISTORY_CELLS[(group // len(FULL_K)) % len(HISTORY_CELLS)]
            k = FULL_K[group % len(FULL_K)]
            d, subject = 0, ""
            if kind in ("KR", "RT", "CB"):
                m = H = 0
            if kind in ("KR", "RT"):
                k = 1
                if kind == "RT":
                    d = DISTRACTORS[group % len(DISTRACTORS)]
                else:
                    subject = tuple(CATALOG)[group % len(CATALOG)]
            domain = multi_domain(kind, group) if kind in KEY_TYPES else ID_DOMAINS[(group // 3) % 4]
            index = group // 4 if kind == "KR" else i
            yield "Logistics" if ood else domain, kind, k, m, H, index, d, subject
