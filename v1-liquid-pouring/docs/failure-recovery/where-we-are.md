# v1 Failure Recovery: Where We Are (16 Dec)

## Done

- **Phase 1** (no training): the 8 failures are made on purpose mid-pour, the watchers notice them, and the boss
  fixes, marks or stops by its 24-rule book. Each case ran once on one scene with a video; every case ended
  with the right kind of decision. Details, rules, results and videos: [phase-1.md](phase-1/phase-1.md).
- **Phase 2, spill watcher, step 1 (camera check):** a new tray camera at the front left corner, 60 degrees
  down, sees 97% of the tray during the pour. Page: [spill-watcher.md](phase-2/spill-watcher/spill-watcher.md).

## Not done

- **Phase 2, spill watcher:** dataset, simple rule, model (YOLO or a small custom network), then in the loop.

## Left out of Phase 1 for now

- The full test over all scenes (144 runs, about 2 hours).
- Picking the source again fails on 2 scenes (seed152 too little, seed156 slide); it stops safely.
- Lip moves away on seed152: the simulation blows up when the source is put back.
- Pouring off large tubes (v1's finger pads can't hold against turning); the tube is marked instead.
