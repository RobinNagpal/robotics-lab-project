"""Where each tube should be after the put back, and the rule that compares it with what the camera sees.

Where each tube should be (``places``) comes from what the robot itself knows, never from the simulator:

- the source: its own cell, where the overhead camera saw it before the job. (Not the cell the put back
  planned: the put back plans it from Step 0's first picture, which on some scenes puts a short tube at its
  tall neighbour's place, and then names the wrong cell; the check's own picture does not have that error);
- the receiver: the cell the put back planned for it, in the destination rack, or in the check rack when the
  boss marked a problem during the pour (the check rack stands at a fixed, known place);
- every other tube: where the overhead camera saw it before the job began (it was not touched).

The height each tube's top should have is its top before the job: every rack's cells have the same floor.

The rule (``judge``), for each place: a tube's top must be seen near it, within what the cell allows, and
within the height it should have: at most HIGH above (more: not fully down) and LOW below (more: fallen).
Any tube seen that matches no place is a tube where none should be (on the table, across a rack, in a wrong
cell, in a hand).

What the cell allows: a tube put back in its cell does not stand quite straight. It rests against the side
of the cell: in 279 put backs of the saved runs (all in their cells), sources leaned 5.5 degrees in the
middle and up to 7.8, receivers up to 6.9. The cell itself stops it at about 8 degrees (Step 3's own limit
for "standing"). Leaning 8 degrees moves a 150 mm tube's top 21 mm off the cell's centre, and lowers it only
2 mm. So the top may be IN_CELL plus what an 8 degree lean moves it from the centre (19 mm for a 100 mm tube,
26 mm for 150 mm, 33 mm for 200 mm); further off, the tube leans more than a cell allows, or is not in it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Limits. Tubes standing straight in cells (1,200 in v1's own layout, Step 0 as in the live check): the top
# was at most 3.4 mm from the cell's centre and its height at most 0.8 mm off.
IN_CELL = (
    0.005  # m: a straight tube's top this close to the cell's centre (or to where an untouched tube stood)
)
MAX_LEAN = 8.0  # degrees: the most a tube leans resting against the side of its cell
# Height: tubes standing right were at most 1.2 mm off (1,417 tubes in the test), tubes resting on the
# rack between cells 3.1 to 4.7 mm high. A lean lowers the top by up to 2 mm (200 mm tube, 8 degrees).
HIGH = 0.002  # m: the top at most this much higher than it should be
LOW = 0.004  # m: and at most this much lower
FLOOR = 0.006  # m: where a tube's bottom rests in a cell, above the table (lab_scene.racks.slot_positions)
NEAR = 0.010  # m: a tube up to this much further off than allowed is still "that tube, off" (else: not there)
PITCH = 0.036  # m: one cell to the next; nothing further than this belongs to a place


@dataclass
class Place:
    name: str  # "the source", "the receiver", "a tube not moved"
    where: str  # "cell 3 of the source rack"
    xy: np.ndarray | None  # None: the put back never planned a cell for it
    top: float  # m: the height its top should have

    @property
    def allowed(self) -> float:
        """How far the top may be from the cell's centre: a straight tube's IN_CELL, plus the lean."""
        return IN_CELL + (self.top - FLOOR) * np.sin(np.radians(MAX_LEAN))


def places(
    before: list[np.ndarray],
    source_start: np.ndarray,
    receiver_start: np.ndarray,
    planned: dict[str, tuple[str, int, np.ndarray]],
) -> list[Place]:
    """``before``: the tubes the overhead camera saw before the job, each (x, y, top). ``source_start`` and
    ``receiver_start``: where the two picked tubes stood then (x, y). ``planned``: for "receiver", the put
    back's (rack, cell, where the tube's bottom goes)."""
    before = [np.asarray(t) for t in before]

    def nearest(xy):
        return int(np.argmin([np.linalg.norm(t[:2] - xy[:2]) for t in before]))

    i_src, i_rec = nearest(source_start), nearest(receiver_start)
    out = [Place("the source", "its own cell in the source rack", before[i_src][:2], before[i_src][2])]
    if "receiver" in planned:
        rack, cell, bottom = planned["receiver"]
        out.append(
            Place(
                "the receiver", f"cell {cell} of the {rack.replace('_', ' ')}", bottom[:2], before[i_rec][2]
            )
        )
    else:
        out.append(Place("the receiver", "no cell (the put back did not plan one)", None, before[i_rec][2]))
    for j, t in enumerate(before):
        if j not in (i_src, i_rec):
            out.append(Place("a tube not moved", "where it stood before the job", t[:2], t[2]))
    return out


def judge(where: list[Place], seen: list[np.ndarray]) -> dict:
    """Compare. ``ok`` and, if not, each problem in words; ``rows`` the numbers for each place."""
    seen = [np.asarray(t) for t in seen]
    pairs = sorted(
        (float(np.linalg.norm(t[:2] - p.xy)), i, j)
        for i, p in enumerate(where)
        if p.xy is not None
        for j, t in enumerate(seen)
    )
    match: dict[int, int] = {}
    used: set[int] = set()
    for d, i, j in pairs:
        if d < min(where[i].allowed + NEAR, PITCH) and i not in match and j not in used:
            match[i] = j
            used.add(j)
    problems, rows = [], []
    for i, p in enumerate(where):
        row = {"name": p.name, "where": p.where}
        if p.xy is None:
            problems.append(f"{p.name}: {p.where}")
        elif i not in match:
            problems.append(f"no tube in {p.where} ({p.name})")
            row["seen"] = False
        else:
            t = seen[match[i]]
            off = float(np.linalg.norm(t[:2] - p.xy))
            dz = float(t[2] - p.top)
            row.update(seen=True, off_mm=round(off * 1000, 1), height_mm=round(dz * 1000, 1))
            row["allowed_mm"] = round(p.allowed * 1000, 1)
            if off > p.allowed:
                problems.append(
                    f"{p.name}'s top is {off * 1000:.0f} mm off the centre of {p.where} (at most "
                    f"{p.allowed * 1000:.0f}): leaning more than the cell allows, or not in it"
                )
            if dz > HIGH:
                problems.append(f"{p.name} stands {dz * 1000:.1f} mm too high in {p.where}: not fully down")
            elif dz < -LOW:
                problems.append(f"{p.name} is {-dz * 1000:.0f} mm too low in {p.where}: leaning or fallen")
        rows.append(row)
    for j, t in enumerate(seen):
        if j not in used:
            problems.append(
                f"a tube where none should be: at x {t[0] * 1000:.0f}, y {t[1] * 1000:.0f} mm, "
                f"its top {t[2] * 1000:.0f} mm above the table"
            )
    return {"ok": not problems, "problems": problems, "rows": rows}
