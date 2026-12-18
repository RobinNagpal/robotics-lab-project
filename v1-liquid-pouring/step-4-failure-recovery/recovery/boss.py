"""The boss's rule book: one fixed table, written before the run, that says what to do for each message.

The boss is not a learned model. It is the session's program (recovery.session), which, whenever a
watcher reports something, looks up the matching row here and does what the row says. Every time a row
is used it is written to the run's log and shown on the video, so a person can check each decision.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    id: str
    when: str  # the step of the job
    message: str  # what a watcher reported
    action: str  # what the boss does


RULES = [
    Rule(
        "R1", "any", "Arm B stopped by the safety stop", "hold; when released: make it safe, measure, go on"
    ),
    Rule(
        "R2",
        "any",
        "a tube is no longer in its arm's fingers",
        "stop everything: Arm B up and away, call a person",
    ),
    Rule("R3", "pouring", "the pour camera sends no picture", "make it safe; wait up to 3 s for the camera"),
    Rule("R4", "waiting", "the camera is back", "read the level when still; agrees with the scale: go on"),
    Rule("R5", "waiting", "the camera is still dead after 3 s", "finish slowly with the scale alone"),
    Rule("R6", "pouring", "the camera and the scale disagree", "make it safe, read both again when still"),
    Rule(
        "R7",
        "checking",
        "they still disagree when still",
        "amount unknown: mark it, receiver to the check rack",
    ),
    Rule(
        "R8",
        "pouring",
        "the source turned or slid in the fingers",
        "make it safe, measure the grip again, line up, go on",
    ),
    Rule(
        "R9",
        "pouring",
        "it turned or slid again, slid far, or would now touch Arm A when tipped",
        "put the source back in its cell and pick it again",
    ),
    Rule("R10", "pouring", "the lip is off the opening", "make it safe, line up again, go on"),
    Rule("R11", "pouring", "balls are landing outside the receiver", "make it safe, line up again, go on"),
    Rule("R12", "pouring", "the receiver reached the maximum fill", "make it safe at once, then check"),
    Rule(
        "R13",
        "pouring",
        "tilted all the way and nothing comes out",
        "the source is empty: stop pouring, then check",
    ),
    Rule("R14", "any", "the same fix failed too often", "mark it: receiver to the check rack"),
    Rule(
        "R15",
        "checking",
        "the level is inside the allowed range",
        "carry on: receiver to the destination rack",
    ),
    Rule("R16", "checking", "too little, and the source still has balls", "top up"),
    Rule(
        "R17",
        "checking",
        "too little, the source is empty or the top-ups are used up",
        "mark it 'too little'",
    ),
    Rule(
        "R18", "checking", "too much, pouring off is allowed", "Arm A pours the extra into the waste beaker"
    ),
    Rule("R19", "checking", "too much, pouring off not allowed or did not work", "mark it 'too much'"),
    Rule("R20", "checking", "over the hard maximum", "do not move the receiver: hold it, call a person"),
    Rule("R21", "checking", "a small spill of a harmless liquid", "write it down, carry on"),
    Rule(
        "R22",
        "checking",
        "a big spill, or a harmful liquid",
        "stop: tubes back, receiver to the check rack, call a person",
    ),
    Rule("R23", "any", "an arm cannot reach where it must go", "make it safe, mark it"),
    Rule("R24", "any", "anything not in this table", "stop everything, call a person"),
    # Phase 2, the lip cameras (17 Dec): after R10 or R11 the lip is measured again with the arm still.
    Rule("R25", "pouring", "measured still, the lip is under 3.5 mm off", "go on"),
    Rule(
        "R26",
        "pouring",
        "measured still, the lip is more than 5.5 mm off",
        "too far to line up safely: stop the pour, tubes back, receiver to the check rack",
    ),
    # The pick check (18 Dec, pick.check): the finger opening during the pick, the lift and the carry.
    Rule(
        "R27",
        "picking",
        "the tube is not in the fingers: they closed on nothing, or closed further while lifting or carrying",
        "stop: both arms hold still where they are, call a person",
    ),
    # The put-back check (18 Dec, placed): one overhead picture once both arms are home.
    Rule(
        "R28",
        "after the put back",
        "a tube is not standing where it should: not in its cell, not fully down, leaning, or somewhere else",
        "stop: write down what is wrong, call a person",
    ),
]

BY_ID = {r.id: r for r in RULES}


# Phase 2 (watchers="phase2"): what the robot does differs for these rules (recovery/session.py)
PHASE2_ACTION = {
    "R8": "stop the pour: tubes back, receiver to the check rack",
    "R10": "make it safe, measure the lip still; 3.5 to 5.5 mm off: line up again once, go on",
    "R11": "make it safe, measure the lip still; 3.5 to 5.5 mm off: line up again once, go on",
    "R14": "mark it: receiver to the check rack",
}
PHASE2_MESSAGE = {"R14": "the pour cannot go on"}


def text(rule_id: str, phase2: bool = False) -> str:
    r = BY_ID[rule_id]
    message = PHASE2_MESSAGE.get(rule_id, r.message) if phase2 else r.message
    action = PHASE2_ACTION.get(rule_id, r.action) if phase2 else r.action
    return f"{r.id}: {message} -> {action}"


class Alarm(Exception):
    """A watcher's report that stops the pour: the rule it matches, and what was seen."""

    def __init__(self, rule_id: str, seen: str):
        super().__init__(f"{rule_id}: {seen}")
        self.rule = rule_id
        self.seen = seen


def table_markdown() -> str:
    """The rule book as a table, for the docs."""
    lines = ["| Rule | When | Message | What the boss does |", "|---|---|---|---|"]
    lines += [f"| {r.id} | {r.when} | {r.message} | {r.action} |" for r in RULES]
    return "\n".join(lines)
