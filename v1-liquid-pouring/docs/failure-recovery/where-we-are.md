# v1 Failure Recovery: Where We Are (16 Dec)

## Done

- **Phase 1** (no training): the 8 failures are made on purpose mid-pour, the watchers notice them, and the boss
  fixes, marks or stops by its 24-rule book. Each case ran once on one scene with a video; every case ended
  with the right kind of decision. Details, rules, results and videos: [phase-1.md](phase-1/phase-1.md).
- **Phase 2, spill watcher:** a new tray camera (front left corner, 60 degrees down, sees 97% of the tray); a
  dataset of 60 pours (5,693 pictures, balls of many colours, some trays already holding balls); a small custom
  network (0.29 M weights, 15 min training). On 10 test pours: right 98% of the time on an empty tray, 93% with
  1 to 3 balls; the boss's small-or-big-spill decision right in 10 of 10. Page:
  [spill-watcher.md](phase-2/spill-watcher/spill-watcher.md).
- **Phase 2, tube in the fingers (medium tubes):** no camera and no model needed. Medium tubes pour without the
  cheat (6 of 7 in the window, none spilled). Normal pattern measured (first ball at 92° when 10% full to 85° at
  80%). A finger-opening rule (0.3 mm wider) caught all 16 turns of 10 to 15° within 0.4 s, with no false alarms.
  Force and twist at the wrist can't feel a medium tube move. Page:
  [tube-in-fingers.md](phase-2/tube-in-fingers/tube-in-fingers.md).

## Not done

- **Spill watcher in the loop:** the network instead of the simulator's count in the live pour, Phase 1's spill
  cases again, a video.
- Maybe more pours for the spill watcher: it is weaker with 4 or more balls (usually off by one).
- **Tube-in-fingers rules in the loop:** the finger-opening alarm as R8, the cheat off for medium tubes, Phase 1's
  turn, slide and drop cases again, a video. Large tubes still need the cheat.
- Watchers 3 (lip over the opening) and 4 ("not normal" detector).

## Left out of Phase 1 for now

- The full test over all scenes (144 runs, about 2 hours).
- Picking the source again fails on 2 scenes (seed152 too little, seed156 slide); it stops safely.
- Lip moves away on seed152: the simulation blows up when the source is put back.
- Pouring off large tubes (v1's finger pads can't hold against turning); the tube is marked instead.
