# v1 Failure Recovery: Where We Are (17 Dec)

## Done

- **Phase 1** (no training): the 8 failures are made on purpose during the pour. The watchers notice them, and
  the boss fixes, marks or stops, using its book of 24 rules. Each case ran once with a video, and every case
  ended with the right kind of decision. See [phase-1.md](phase-1/phase-1.md).
- **Phase 2, spill watcher:**
  - A new camera looks at the tray, and a small network counts the balls in it.
  - On 10 test pours, the small-or-big-spill decision was right in all 10.
  - **Now in the live pour.** In a 12-run test: no false alarms, both big spills stopped, small spills
    counted right.
  - See [spill-watcher.md](phase-2/spill-watcher/spill-watcher.md).
- **Phase 2, tube in the fingers (medium tubes):**
  - No camera and no model needed. Medium tubes pour without the cheat.
  - The robot notices a turn by its fingers opening a little (0.3 mm).
  - **Now in the live pour, with the cheat off for medium tubes.** In the 12-run test: the normal pours were not
    disturbed, and every turn, slide and fall was noticed, with 1 ball spilled at most.
  - When the tube moves in the fingers, the pour now **stops** and the receiver goes to the check rack. Picking
    the tube again, as in Phase 1, lost the receiver without the cheat.
  - See [tube-in-fingers.md](phase-2/tube-in-fingers/tube-in-fingers.md).
- **Phase 2, lip watcher** (17 Dec):
  - A new camera across the table, with the pour camera: together they see the lip's place in all three
    directions (along the pour, sideways, height).
  - A small network finds the lip and the centre of the opening in each picture. On 10 test pours it was off by
    about 0.1 mm, and the alarm decision was right in 99% of pictures (the wrong ones within 1 mm of the
    limit). The simple template rule was right in 65%.
  - **Now in the live pour.** In a 15-run test: no false alarms, every lip moved off was noticed, and the
    other watchers' decisions were the same as before.
  - **But lining up again with the cameras works in only 2 of 4 pours** (with the truth: 4 of 4).
  - See [lip-watcher.md](phase-2/lip-watcher/lip-watcher.md).
- The Phase 2 watchers are switched on with `--watchers phase2`. Without it, everything runs as in Phase 1.

## Not done

- **Picking the tube again without the cheat:** the second pick holds a medium tube low, and the next pour lost
  the receiver. Until this is fixed, the pour stops instead.
- The full test with the Phase 2 watchers (only a 12-run test so far).
- Maybe more pours for the spill watcher: it counts too few with 4 or more balls. The decisions were still right.
- Large tubes still need the cheat.
- **Lining up again with the lip cameras** (2 of 4 pours; with the truth 4 of 4).
- Watcher 4 ("not normal" detector).

## Left out of Phase 1 for now

- The full test over all scenes (144 runs, about 2 hours).
- Picking the source again fails on 2 scenes (seed152 too little, seed156 slide); it stops safely.
- Lip moves away on seed152: the simulation blows up when the source is put back.
- Pouring off large tubes (v1's finger pads can't hold against turning); the tube is marked instead.
- Putting the tubes back sometimes fails (old Step 3 code). It happened in 3 of the 12 Phase 2 test runs.
