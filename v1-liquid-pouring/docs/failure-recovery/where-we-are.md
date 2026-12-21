# v1 Failure Recovery: Where We Are (18 Dec, wrapped up)

The work is wrapped up: Phase 1 and Phase 2 are done (three watchers, and two checks instead of the 4th
watcher). What is left is listed below, for later. The plan is in [plan.md](plan.md).

## Done

- **Phase 1** (no training): the 8 failures are made on purpose during the pour. The watchers notice them, and
  the boss fixes, marks or stops, using its book of rules. Each case ran once with a video, and every case
  ended with the right kind of decision. See [phase-1.md](phase-1/phase-1.md).
- **Phase 2, spill watcher:**
  - A new camera looks at the tray, and a small network counts the balls in it.
  - On 10 test pours, the small-or-big-spill decision was right in all 10.
  - **In the live pour.** In a 12-run test: no false alarms, both big spills stopped, small spills counted
    right.
  - See [spill-watcher.md](phase-2/spill-watcher/spill-watcher.md).
- **Phase 2, tube in the fingers (medium tubes):**
  - No camera and no model needed. Medium tubes pour without the cheat.
  - The robot notices a turn by its fingers opening a little (0.3 mm).
  - **In the live pour, with the cheat off for medium tubes.** In the 12-run test: the normal pours were not
    disturbed, and every turn, slide and fall was noticed, with 1 ball spilled at most.
  - When the tube moves in the fingers, the pour **stops** and the receiver goes to the check rack.
  - See [tube-in-fingers.md](phase-2/tube-in-fingers/tube-in-fingers.md).
- **Phase 2, lip watcher:**
  - A new camera across the table, with the pour camera: together they see where the pouring edge is over the
    opening, in all three directions. A small network finds the points in each picture: about 0.1 mm off.
  - **In the live pour.** Noticing and fixing use only the cameras. If the edge is more than 3.5 mm off, the
    robot tips back and measures again: under 3.5 mm it goes on; 3.5 to 5.5 mm it moves the tube back once and
    goes on; over 5.5 mm it stops the pour and the receiver goes to the check rack.
  - In a 20-run test: no false alarms; receiver jumps of 3 to 4 mm fixed (7 of 8), 6 mm stopped safely (4 of 4).
  - Two videos (18 Dec): a 4 mm jump lined up, a 6 mm jump stopped.
  - The one pour marked "amount unknown" was looked into (18 Dec): the old level network reads high on that
    scene, even with no failure. Not caused by the lip watcher.
  - See [lip-watcher.md](phase-2/lip-watcher/lip-watcher.md).
- **Put-back check** (18 Dec): after the put back, one overhead picture (Step 0's camera and detector, no new
  model) checks every tube stands where it should: the source in its own cell, the receiver in its cell of the
  destination rack or the check rack, the others where they stood. If not: rule R28, stop, call a person.
  - Quick test, 260 job ends made on purpose: every tube in a wrong cell, not fully down, lying on the table or
    a rack, or gone was caught (111 of 116; the 5 missed lean 8 to 9 degrees in their own cell, at the limit);
    2 false alarms in 144 right ones.
  - Live test, 10 runs: all 5 put backs that really went wrong caught (the old Step 3 problem: source in the
    wrong cell); 1 false alarm (a rack knocked and turned).
  - See [put-back-check.md](phase-2/put-back-check/put-back-check.md).
- The Phase 2 watchers are switched on with `--watchers phase2`. Without it, everything runs as in Phase 1.
- **The whole job in one run** (18 Dec): Step 0, the pick with the pick check, the pour with every watcher,
  the put back and the put-back check, with nothing saved in between (`recovery.job`). Nothing that worked
  before was changed. 7-run test: every model and check ran in its turn, every alarm right. See
  [whole-job.md](phase-2/whole-job/whole-job.md).
- **Pick check** (18 Dec): is the tube really in the fingers after the pick?
  - Felt by the finger opening alone: if the tube stays in the rack or drops back, the fingers close all the
    way, before the arm moves sideways. No camera, no model.
  - Test: no false alarms in 8 normal runs; 13 of 13 tubes made to drop were noticed (rule R27: stop, call a
    person).
  - See [pick-check.md](phase-2/pick-check/pick-check.md).

## Left for later

- **Next step: one retry after the pick check** (decided 18 Dec, not built yet). Today R27 stops the job and
  calls a person. Instead:
  - **The fingers closed on nothing** (the tube was missed and never lifted): open, move back, look again with
    the wrist camera, and pick once more.
  - **The tube dropped during the lift:** first one overhead picture, read with the put-back check's code. If
    the tube stands in its own cell, pick once more, with a different hold from the grasp network. If not, stop
    and call a person, as now. (In the drop tests, 12 of 15 tubes landed back standing in their cell.)
  - Only one retry. If it fails again, stop and call a person.
  - Mostly joining parts that exist: the "pick again" code (wrist camera and grasp network) and the put-back
    check. Plus a new rule in the boss's book and a small test (about 10 to 15 minutes).
- **Watcher 4, the "not normal" detector:** dropped (18 Dec): every planned failure already has its own
  watcher. Two simple checks replace it: the pick check and the put-back check (both done, above).
- **The full tests over all scenes:** not run (decided 18 Dec): Phase 1 (144 runs, about 2 to 2.5 hours) and
  Phase 2 (52 runs, about 1 hour). Only small tests so far (12, 20 and 10 runs).
- **Phase 3:** teach ACT to recover. Only after the plain ACT pour works better.
- **Picking the tube again without the cheat:** the second pick holds a medium tube low, and the next pour lost
  the receiver. Until this is fixed, the pour stops instead.
- **Large tubes** still need the cheat; pouring off large tubes doesn't work (v1's finger pads).
- **Lip watcher:** lining up after a big move (over 5.5 mm) is not safe, so the pour stops instead. Moves just
  under the limit knocked the receiver out once, on the scene where the hands sit closest.
- **Still from the simulator:** the scale (the true ball count; v1's receiver is held in the air, so there is
  nowhere to put a real scale), and the receiver's place when the tube first moves in.
- **The spill watcher** counts too few with 4 or more balls in the tray. The decisions were still right.
- **Phase 1 scenes:** picking the source again fails on 2 scenes (seed152, seed156; it stops safely); on seed152
  the simulation blows up when the source is put back after a line-up.
- **Old problems, not from this work:** putting the tubes back sometimes fails (Step 3 code; 3 of the 12 Phase 2
  test runs); the level network reads a few points high on seed151.
