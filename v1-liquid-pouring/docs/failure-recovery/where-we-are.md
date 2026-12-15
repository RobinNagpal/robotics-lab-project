# v1 Failure Recovery: Where We Are (end of 15 Dec)

Phase 1 of [the plan](plan.md) is built in `v1-liquid-pouring/step-4-failure-recovery/`. Each failure is made
on purpose in the middle of a pour; the watchers notice it, and the boss follows its rule book (24 rules,
`recovery/boss.py`).

## Done

- **New objects:** a tray under the pouring point, a waste beaker and a check rack (`recovery/scene.py`). They
  are added to the scene through a small optional hook in `simulation-environment/lab_scene/scene.py`.
- **Failure maker** (`recovery/faults.py`) with 12 cases covering the 8 failures. **Job sheet:** target 50%,
  allowed 48 to 52%, max 80%, hard max 90%, liquid harmless, pouring off allowed.
- **Watchers** (`recovery/session.py`): the level CNN as the camera, the true ball count as the scale, and the
  tube in Arm B's fingers (turn, slide, finger gap). Arm A's tube is watched too, along with the lip, spills,
  max fill and the camera's picture. Their limits were set from normal pours.
- **Fixes:** make it safe (tip back to 70 degrees), line up again, top up, grip again, put the source back and
  pick it again (`repick.py`), pour off into the waste beaker (`pour_off.py`), mark the tube and put it in the
  check rack, or stop and call a person.
- **One video per case** in [videos/](videos/), low quality, with the boss's decisions written under the picture.

## Results on one scene each (seed150 large; too much and arm stop on seed151 medium)

| # | Case | What the boss did | End |
|---|---|---|---|
| 1 | too much | poured 10 balls off into the waste beaker | 49.5%, fixed |
| 1 | too much, high target (large) | pour-off stopped: the large tube turns in Arm A's fingers | marked "too much", check rack |
| 2 | too little | topped up, source empty | marked "too little", check rack |
| 3 | small spill | written down, carried on | 51%, pass |
| 3 | big spill | stopped, called a person | stopped, check rack |
| 4 | turn in fingers | measured the grip again, lined up, topped up | 50.5%, fixed |
| 4 | slide in fingers | put the source back, picked it again | 50.0%, fixed |
| 5 | lip moves away | lined up again, topped up | 50.0%, fixed |
| 6 | camera dead | waited 3 s, finished slowly with the scale | 50.0% (Step 3 then failed to set the source down: old problem) |
| 6 | camera wrong | camera and scale disagree | marked "amount unknown", check rack |
| 7 | arm stops | held, then made safe and went on | 49.5% |
| 8 | source falls | noticed at once, stopped everything | stopped |

## Not done

- **The full test needs a fresh run.** The first full test (6 scenes, recovery on and off) reused worker
  processes, and some later runs got wrong camera readings. Every run now gets a fresh process, and the code has
  changed since. Options: all 144 runs (about 80 min at 6 workers), recovery on plus off on 2 scenes (96 runs,
  about 55 min), or recovery on only (72 runs, about 40 min). Ask before starting.
- **New problems still open** (caused by our changes, to fix):
  - Re-pick fails on 2 scenes (seed152 too little, seed156 slide): Arm B can't take the source out of the pour
    without touching something. It now stops safely, still holding the tube.
  - 5-lip-away on seed152: the pour ends right (50%), but when Arm B lifts the source to put it back, the
    simulation blows up and both tubes are thrown. This happens only after "line up again".
- **The 5-lip-away video** was overwritten by that broken seed152 run. Record it again on seed150:
  `pixi run python -m recovery.run --cases 5-lip-away --starts seed150_size200 --modes on --film`.
- **Pour off on large tubes** doesn't work in the v1 scene: v1's finger pads have no grip against turning (v3
  added `PAD_TORSION`). This is a scene limit, left as it is, and the tube is marked instead.
- **Old problems, left out** (already in Steps 1b to 3): seed151 puts the source in cell 6, not its own cell;
  Step 3 sometimes finds no way to set the source down; Arm A's grip slowly slips.
- **Docs:** `failure-recovery.md` (how each failure is made, noticed and fixed, the rule table from
  `boss.table_markdown()`, results and videos) is not written yet.

## How to run

From `step-4-failure-recovery/`: `make test`, or
`pixi run python -m recovery.run --cases <case …> --starts <scene …> --modes on off --workers 6 [--film]`.
Results go in `runs/` (not in git). Cases are listed in `recovery/faults.py` (`CASES`).
