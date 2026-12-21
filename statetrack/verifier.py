"""Exact tool execution and a reference policy that consumes only rendered requests."""

import json

from .episodes import compact, digest
from .facts import ANSWERS
from .world import DOMAINS, STRINGS, public_turn


def solve_request(message, checkpoint=None):
    """The only inputs are model-visible text/tools and the policy's prior memory."""
    _, payload = message["user"].split("\n", 1)
    request = json.loads(payload)
    obs = request["observation"]
    if "rules" in obs:
        current = obs["initial"]
        locations = obs["locations"]
        transitions = {event: dict(zip(locations, table)) for event, table in obs["rules"].items()}
        for event in obs["events"]:
            current = transitions[event][current]
        value = checkpoint = current
    elif "transfers" in obs:
        value = checkpoint = (obs["opening_cents"] + sum(row["signed_cents"] for row in obs["transfers"])
                              - sum(row["fee_cents"] for row in obs["transfers"]))
    elif "successors" in obs:
        value = obs["start"]
        for _ in range(obs["hops"]):
            value = obs["successors"][value]
        checkpoint = value
    elif "signed_revisions" in obs:
        checkpoint = obs["opening"]
        for delta in obs["signed_revisions"]:
            checkpoint += delta
        value = checkpoint % obs["divisor"]
    elif "candidates" in obs:
        target = obs["candidates"][obs["target_position"] - 1]
        value = ANSWERS[obs["kind"]][target]
    elif "records" in obs:
        (value,) = [entry["value"] for entry in obs["records"] if entry["key"] == obs["target_key"]]
    elif "subject" in obs:
        value = ANSWERS[obs["kind"]][obs["subject"]]
    elif "directory" in obs:
        value = obs["directory"][obs["key"]]
    elif "translate_checkpoint_with" in obs:
        value = obs["translate_checkpoint_with"][checkpoint]
    elif "remainder_of_checkpoint_modulo" in obs:
        value = checkpoint % obs["remainder_of_checkpoint_modulo"]
    else:
        value = obs["reference"]
    return {"name": request["operation"], "arguments": {"record": request["record"], "value": value}}, checkpoint


def replay(episode):
    checkpoint = None
    calls = []
    for i in range(len(episode["turns"])):
        call, checkpoint = solve_request(public_turn(episode, i), checkpoint)
        calls.append(call)
    return calls


def apply_call(domain, database, call):
    """Execute one typed field update. Malformed calls leave the database intact."""
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return False
    name, args = call["name"], call["arguments"]
    if name not in DOMAINS[domain] or not isinstance(args, dict) or set(args) != {"record", "value"}:
        return False
    value_type = str if STRINGS[DOMAINS[domain].index(name)] else int
    if type(args["value"]) is not value_type or type(args["record"]) is not str:
        return False
    database.setdefault(args["record"], {})[name] = args["value"]
    return True


def verify(episode, key, calls):
    if episode["id"] != key["id"] or len(episode["turns"]) != len(key["actions"]):
        raise ValueError("misaligned episode and key")
    database = {}
    actions_ok = []
    for index, call in enumerate(calls):
        accepted = apply_call(episode["domain"], database, call)
        actions_ok.append(accepted and index < len(key["actions"]) and compact(call) == compact(key["actions"][index]))
    actions_ok.extend([False] * (len(key["actions"]) - len(calls)))
    final_ok = digest(database) == key["final_state_sha256"]
    return {"action_ok": actions_ok, "final_state_ok": final_ok,
            "success": len(calls) == len(key["actions"]) and final_ok and all(actions_ok)}
