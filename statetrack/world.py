"""Public tool contracts, domain vocabulary and candidate-facing observation boundary."""

import json

from .facts import QUESTIONS


# Each operation writes a different field in the named domain record.
DOMAINS = {
    "Ledger": ("file_account_region", "post_balance_cents", "bind_beneficiary", "file_wire_reference",
               "file_alphabetic_code", "file_numeric_code"),
    "Inventory": ("place_stock", "book_lot_quantity", "bind_supplier", "file_bin_reference",
                  "file_alphabetic_mark", "file_numeric_mark"),
    "FileSys": ("set_working_directory", "set_quota_bytes", "bind_symlink", "file_inode_reference",
                "set_text_attribute", "set_integer_attribute"),
    "Calendar": ("reserve_slot", "set_duration_minutes", "bind_organizer", "file_room_reference",
                 "set_location_code", "set_numeric_tag"),
    "Logistics": ("route_consignment", "book_duty_cents", "nominate_carrier", "stamp_waybill",
                  "declare_customs_mark", "declare_customs_number"),
}
LOCATIONS = {
    "Inventory": ("rack", "restock", "dispatch", "return"),
    "FileSys": ("dir", "rename", "move", "remount"),
    "Calendar": ("slot", "reschedule", "exchange", "rebook"),
    "Logistics": ("hub", "diversion", "bonded_transit", "release"),
}
ID_DOMAINS = tuple(d for d in DOMAINS if d != "Logistics")
PREFIX = {"fit_single": "elm", "boundary_multi": "ash", "ood_test": "quay", "train_rl": "birch"}
STRINGS = (True, False, True, True, True, False)

# Shared JSON field names are an input protocol. All candidate-facing prose is bank-specific.
TEXT = {
    "eval": {
        "system": "Maintain the indicated record. Call one listed tool with record and value each turn.",
        "fact_panel": "Consider the ordered candidates. Look up the requested standard from your own knowledge for the single candidate at target_position (1-based). File only its value.",
        "retrieval_panel": "Search the records for target_key. File only its matching value.",
        "state": "Apply the named rearrangements in sequence to the initial location. Each rule lists the destinations in locations order. File the last location.",
        "balance": "Start at opening cents. Each transfer credits signed_cents and deducts fee_cents. Post the closing balance in integer cents.",
        "links": "Start at the named entity and follow exactly hops successor links. Bind the entity you reach.",
        "plan": "Starting with opening units, apply the signed revisions in order. Retain the revised total as the original plan. File its remainder modulo the stated divisor.",
        "fact": "Enter the requested standard for this subject from your own knowledge.",
        "lookup": "Use the directory entry whose key matches the requested key. Enter its value.",
        "reuse": "Refer back to the original checkpoint in turn one. Encode it using this turn's conversion.",
        "ticket": "Copy the reference from this turn's local ticket into the record.",
    },
    "train": {
        "system": "You operate a record desk. For every request submit a single tool call that supplies the record identifier and the new value.",
        "state": "Trace the item from its starting site through every event. Read the replacement sites against the ordered site list. Register where the item ends up.",
        "balance": "Reconcile the account from its initial credit in cents. Apply each signed movement less its service charge and book the outstanding amount.",
        "links": "Walk the successor directory from the supplied starting point for the specified distance and register the resulting counterparty.",
        "plan": "Revise the starting allocation by all listed changes. Remember that allocation for later. Submit the residue after division by divisor.",
        "fact": "Supply the conventional designation associated with the named subject.",
        "lookup": "Find the matching key in the enclosed index and transcribe the associated entry.",
        "reuse": "Retrieve the first request's checkpoint and process the attached conversion for the new record.",
        "ticket": "Register the local ticket's reference as written.",
    },
    "ood": {
        "system": "Work the freight control desk. Each dispatch requires one manifest amendment chosen from the available functions, carrying a record and a value.",
        "state": "Track the parcel from its origin hub. For each transit notice, the routing key gives the onward hubs in the printed hub order. Lodge its current hub.",
        "balance": "Clear the waybill from its opening duty in cents. For each customs adjustment add signed_cents and subtract the handling levy fee_cents. Book the net duty.",
        "links": "Trace successive carrier handoffs from the originating party for the indicated number of legs. Nominate the resulting carrier.",
        "plan": "Build the original consignment load from the opening tally and all signed amendments. Declare the units left after filling containers of divisor units.",
        "lookup": "Consult the dispatch manifest. Stamp the consignment with the entry against the requested waybill key.",
        "reuse": "Reopen the original consignment checkpoint from the first dispatch and apply the enclosed customs conversion.",
        "ticket": "Stamp the new waybill with the reference on this consignment slip.",
    },
}


def bank(split):
    return {"train_rl": "train", "ood_test": "ood"}.get(split, "eval")


def tools_for(domain):
    schemas = []
    for name, is_string in zip(DOMAINS[domain], STRINGS):
        schema = {
            "type": "object",
            "properties": {"record": {"type": "string"}, "value": {"type": "string" if is_string else "integer"}},
            "required": ["record", "value"], "additionalProperties": False,
        }
        schemas.append({"type": "function", "function": {
            "name": name, "description": f"Set the {name.replace('_', ' ')} field in the indicated {domain} record.",
            "parameters": schema,
        }})
    return schemas


def public_turn(episode, index):
    """Return a chat-ready turn. A runner appends only its own prior calls/observations."""
    turn = episode["turns"][index]
    instructions = TEXT[bank(episode["split"])]
    request = {"operation": turn["operation"], "record": turn["record"], "observation": turn["observation"]}
    if turn["kind"] in ("fact", "fact_panel"):
        request["requested_standard"] = QUESTIONS[turn["observation"]["kind"]]
    user = instructions[turn["kind"]] + "\n" + json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    return {"system": instructions["system"], "user": user, "tools": tools_for(episode["domain"])}
