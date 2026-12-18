"""Steps 3 and 4 after a watched pour: the source back in its own cell, the receiver in the destination
rack, or in the check rack when the boss marked it. Step 3's own code (putback.place), only the
receiver's rack chosen here.
"""

from __future__ import annotations

import numpy as np
from carry.episode import RECEIVER_ARM, SOURCE_ARM
from carry.motion import Blocked
from putback.place import PutBack, untip
from putback.workflow import options, where


def in_check_rack(data, tube: str) -> dict:
    """Step 3's "is it standing in a cell" check, for the check rack (fixed parts, no body of its own)."""
    from putback.upright import lean
    from putback.workflow import FLOOR, IN_CELL, STANDING

    from . import scene

    cells = np.array(scene.check_cells())
    bottom = data.body(tube).xpos
    d = np.linalg.norm(cells[:, :2] - bottom[:2], axis=1)
    i = int(np.argmin(d))
    tilt = lean(data, tube)
    return {
        "cell": i,
        "off_mm": round(float(d[i]) * 1000, 1),
        "lean_deg": round(tilt, 1),
        "height_mm": round(float(bottom[2] - FLOOR) * 1000, 1),
        "in_cell": bool(d[i] < IN_CELL and tilt < STANDING and abs(bottom[2] - cells[i][2]) < 0.004),
    }


def _place(put: PutBack, arm: str, tube: str, options: list, s, rack: str = "") -> None:
    """Step 3's plan and run; if a move is blocked on the way (each move is checked again just before it
    is made), plan once more from where the tube is then and go on. The cell each plan chose is noted in
    ``s.planned`` (the put-back check compares with it)."""

    def plan():
        p = put.plan(arm, tube, options)
        key = "source" if tube == s.source else "receiver"
        s.planned[key] = (rack, int(p.cell), np.asarray(p.bottom, dtype=float).copy())
        return p

    try:
        put.run(arm, tube, plan())
    except Blocked as e:
        s.say(f"{arm}: a move was blocked ({str(e)[:60]}), planning again from here")
        put.run(arm, tube, plan())


def put_back(session, rack: str) -> dict:
    s = session
    sim = s.sim
    model, data = s.model, s.data
    put = PutBack(model, data, s.seen["table"].tallest_rim, s.step)
    to_source, to_destination = options(
        s.seen["table"], s.seen["picked"], data.body(f"{RECEIVER_ARM}/base").xpos
    )
    if rack == "check_rack":
        from . import scene

        base = data.body(f"{RECEIVER_ARM}/base").xpos
        cells = scene.check_cells()
        order = sorted(range(len(cells)), key=lambda i: np.linalg.norm(cells[i][:2] - base[:2]))
        to_receiver = [(i, cells[i], scene.CHECK_RACK_BODY) for i in order]
    else:
        to_receiver = to_destination
    out = {"ok": False, "rack": rack, "failure": None}
    s.planned = {}
    try:
        s.phase = "put back: source"
        untip(sim, s.step)
        put.say(SOURCE_ARM, "upright")
        _place(put, SOURCE_ARM, s.source, to_source, s, "source_rack")
        s.phase = f"put back: receiver to the {rack.replace('_', ' ')}"
        _place(put, RECEIVER_ARM, s.receiver, to_receiver, s, rack)
    except Blocked as e:
        out["failure"] = str(e)
    s.phase = "done"
    for _ in range(int(1.0 / model.opt.timestep)):
        s.step()
    src = where(data, s.source, "source_rack")
    rec = where(data, s.receiver, rack) if rack != "check_rack" else in_check_rack(data, s.receiver)
    own = int(s.seen["truth"].source_slots[s.source])
    out.update(
        {
            "source": {**src, "own_cell": src["cell"] == own},
            "receiver": rec,
            "log": put.log,
        }
    )
    out["ok"] = bool(out["failure"] is None and src["in_cell"] and src["cell"] == own and rec["in_cell"])
    s.say(
        f"put back: source {'in its cell' if out['source']['in_cell'] else 'NOT in its cell'}, "
        f"receiver {'in' if rec['in_cell'] else 'NOT in'} the {rack.replace('_', ' ')}"
    )
    return out
