"""Sample the public evidence and an independent key at the same time."""

import hashlib
import json
import random
import string

from .facts import CATALOG
from .world import DOMAINS, LOCATIONS, PREFIX, bank


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(compact(value).encode()).hexdigest()


def letters(number, size):
    return "".join(chr(97 + number // 26 ** i % 26) for i in reversed(range(size)))


def candidate_names(rng, namespace, count):
    return [namespace + letters(n, 4) for n in rng.sample(range(26 ** 4), count)]


def state_task(rng, domain, namespace, k):
    site, *verbs = LOCATIONS[domain]
    names = candidate_names(rng, namespace + "-" + site + "-", 6)
    # Each operation moves every site. Dropping any single event changes the
    # final site because every later event is injective.
    rules = {}
    for verb in verbs:
        while True:
            after = rng.sample(names, len(names))
            if after not in rules.values() and all(x != y for x, y in zip(names, after)):
                rules[verb] = after
                break
    events = rng.choices(verbs, k=k)
    start = rng.choice(names)
    current = start
    for event in events:
        current = rules[event][names.index(current)]
    return "state", {"locations": names, "initial": start, "rules": rules, "events": events}, current, current, 0


def balance_task(rng, k):
    opening = rng.randint(800000, 980000)
    transfers = []
    balance = opening
    for _ in range(k):
        amount = rng.choice((-1, 1)) * rng.randint(100, 9900)
        fee = rng.randint(1, 97)
        transfers.append({"signed_cents": amount, "fee_cents": fee})
        balance += amount - fee
    return "balance", {"opening_cents": opening, "transfers": transfers}, balance, balance, 1


def links_task(rng, namespace, k):
    cycle = candidate_names(rng, namespace + "-ref-", 2 * k + 5)
    edges = list(zip(cycle, cycle[1:] + cycle[:1]))
    rng.shuffle(edges)
    return "links", {"start": cycle[0], "hops": k, "successors": dict(edges)}, cycle[k], cycle[k], 2


def lookup_task(rng, namespace, d):
    keys = candidate_names(rng, namespace + "-key-", d + 1)
    values = candidate_names(rng, namespace + "-tag-", d + 1)
    index = rng.randrange(d + 1)
    return "lookup", {"key": keys[index], "directory": dict(zip(keys, values))}, values[index], values[index], 3


def first_request(rng, split, kind, domain, k, d, subject, index):
    namespace = PREFIX[split]
    if kind == "ST-FSM":
        return state_task(rng, domain, namespace, k)
    if kind == "ST-Arith":
        return balance_task(rng, k)
    if kind == "CB":
        return links_task(rng, namespace, k)
    if kind == "RT":
        return lookup_task(rng, namespace, d)
    if kind == "KR":
        pool = CATALOG[subject][50:] if split == "train_rl" else CATALOG[subject][:50]
        cue, value = pool[index % len(pool)]
        return "fact", {"kind": subject, "subject": cue}, value, value, 4 if isinstance(value, str) else 5
    if kind == "PR":
        opening = rng.randrange(800000, 900000)
        changes = [rng.choice((-1, 1)) * rng.randrange(101, 9000) for _ in range(k)]
        checkpoint = opening + sum(changes)
        divisor = rng.choice((83, 89, 97))
        evidence = {"opening": opening, "signed_revisions": changes, "divisor": divisor}
        return "plan", evidence, checkpoint, checkpoint % divisor, 5
    raise ValueError(f"unknown class {kind}")


def make_episode(seed, split, domain, kind, k, m, H, index, d=0, subject=""):
    if not (k > 0 and 0 <= m <= H and (domain == "Logistics") == (split == "ood_test")):
        raise ValueError("invalid depth, horizon, reuse count or domain")
    if kind in ("KR", "RT") and k != 1:
        raise ValueError("controls have k=1")
    if kind in ("CB", "KR", "RT") and (m or H):
        raise ValueError("binding and direct controls require a single turn")
    if kind == "RT" and d not in (2, 8, 32):
        raise ValueError("retrieval requires 2, 8 or 32 distractors")
    if kind == "KR" and subject not in CATALOG:
        raise ValueError("unknown knowledge family")
    identity = [seed, split, domain, kind, k, m, H, d, subject, index]
    episode_id = digest(identity)[:32]
    rng = random.Random(int(episode_id, 16))
    namespace = PREFIX[split]
    op = DOMAINS[domain]
    first_kind, obs, checkpoint, value, slot = first_request(rng, split, kind, domain, k, d, subject, index)
    records = candidate_names(rng, namespace + "-rec-", H + 1)
    turns = []
    calls = []
    database = {}

    def append(turn_kind, observation, field, answer):
        record = records[len(turns)]
        turns.append({"kind": turn_kind, "operation": op[field], "record": record, "observation": observation})
        calls.append({"name": op[field], "arguments": {"record": record, "value": answer}})
        database[record] = {op[field]: answer}

    append(first_kind, obs, slot, value)
    reuse = set(rng.sample(range(1, H + 1), m))
    divisors = iter(rng.sample((101, 103, 107, 109, 113, 127, 131), m))
    for t in range(1, H + 1):
        if t not in reuse:
            reference = namespace + "-slip-" + "".join(rng.choices(string.ascii_lowercase, k=6))
            append("ticket", {"reference": reference}, 3, reference)
        elif kind == "ST-FSM":
            destinations = candidate_names(rng, namespace + "-dispatch-", len(obs["locations"]))
            mapping = dict(zip(obs["locations"], destinations))
            append("reuse", {"translate_checkpoint_with": mapping}, 3, mapping[checkpoint])
        else:
            divisor = next(divisors)
            append("reuse", {"remainder_of_checkpoint_modulo": divisor}, 5, checkpoint % divisor)

    episode = {"id": episode_id, "split": split, "domain": domain, "type": kind,
               "k": k, "m": m, "H": H, "d": d, "template_id": bank(split) + "/" + first_kind,
               "turns": turns}
    key = {"id": episode_id, "actions": calls, "final_state_sha256": digest(database)}
    return episode, key
