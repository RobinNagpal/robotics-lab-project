"""The programmed insertion: fixed rules on the same input as the model, giving the same 5 outputs.

It is the number the trained model must beat, and it stands in for the model anywhere one is needed (the v3
run works with either: v3/place.py takes any ``policy(obs) -> action``). Its rules:

- sideways: move at the rack's speed, plus 5 times the slot's offset per second (close the gap);
- above the top plate: go down at 2 cm/s only while lined up within 1 mm, else wait over the slot; stiff;
- through the top plate and below: soft sideways, go down at 1.5 cm/s, stop while the push up is over 1.5 N;
- the tip within 2.5 mm of resting: let go.
"""

from __future__ import annotations

from . import core
from .geometry import TOP_PLATE_H

GAIN = 5.0  # 1/s: sideways speed per metre of offset
LINED_UP = 0.001
ABOVE_SPEED, INSIDE_SPEED = 0.02, 0.015
PUSH_STOP = 1.5
LET_GO = 0.0025


def act(xp, obs):
    """``obs``: core.observe's 22 numbers (any leading batch shape). Returns 5 actions in -1..1."""
    push = obs[..., 0:3] * core.PUSH_SCALE
    h = obs[..., 6] * core.H_SCALE
    offset = obs[..., 7:9] * core.OFFSET_SCALE
    rack_speed = obs[..., 9:11] * core.SPEED_SCALE
    side = xp.clip((rack_speed + GAIN * offset) / core.MAX_SIDE_SPEED, -1.0, 1.0)
    above = h > TOP_PLATE_H + 0.003
    lined_up = xp.linalg.norm(offset, axis=-1) < LINED_UP
    down = xp.where(
        above, xp.where(lined_up, ABOVE_SPEED, 0.0), xp.where(push[..., 2] > PUSH_STOP, 0.0, INSIDE_SPEED)
    )
    down = xp.where(h < LET_GO, 0.0, down)
    vertical = -down / core.MAX_DOWN_SPEED
    soft = xp.where(above, -1.0, 1.0)
    release = xp.where(h < LET_GO, 1.0, -1.0)
    return xp.concatenate(
        [side, vertical[..., None], soft[..., None] + 0.0 * vertical[..., None], release[..., None]], axis=-1
    )
