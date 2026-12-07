# 0. Where We Are (7 Dec 2026)

The safety feature is built and works in the simulation. A camera on the ceiling watches the bench. When a
person's hand comes too close to the moving robot, the arm slows down or stops. A person reached in 96 times
during real jobs, and the robot never touched them while it was moving. The first phase of the testing for
notified bodies is done: on a sealed test set nobody had seen, the detector met its picture targets, but the
closed-loop test failed: in 3 of 295 counted reaches the stop came late, with no touch
([3.2 Phase 1 results](3-testing/3.2-phase-1-results.md)). The "break it on purpose" tests (Package 3) passed:
450 camera, detector and emergency-stop faults injected in real jobs, all handled safely
([3.3 Package 3 results](3-testing/3.3-package-3-results.md)).

## Done

| Part | What it does | Result |
|---|---|---|
| Person in the scene | a simulated arm and hand that reaches into the bench at random | v3's physics and cameras unchanged (tested) |
| Safety camera | a colour + depth camera on the ceiling | sees the whole area round the robot |
| Hand detector (YOLO v5) | finds hands in the camera's picture | misses 3 of 840 hands close to the robot; 0 false alarms in 2,671 pictures with nobody there |
| Safety layer | slows, holds or stops the arm; watchdog; speed limits; signed log and model list | 93 tests pass |
| Stop distance and gentle stop | how close a hand may come, worked out from how fast the system reacts and stops | every stop finished in the time allowed |
| Floor scanner | slows the arm as soon as someone steps up to the bench | fixed the one touch we had without it |
| Test preparation | a fingerprint for every training and test picture; the test procedure frozen in a signed record; a sealed test set of 7,650 new pictures from 12 jobs never used, locked away until the final test | no picture or job shared; at least 299 hands close to the robot for every condition but partly hidden hands |
| Whole system, a person reaching in | 4 test jobs, 96 reaches | **0 touches while the robot moved**; 3 of 4 jobs balanced |
| **Test phase 1 (sealed set, 4 Dec)** | v5 measured once, under a signed procedure, on 7,650 new pictures and 12 new jobs | missed 16 of 3,252 hands close to the robot (**≤ 0.75%**, target 1%); **0 false alarms** in 7,272 empty-bench pictures; closed loop, 875 reaches in 3 passes: **3 late stop commands in 295 counted reaches** (no touch), 60 hands first seen too close: **fail** |
| Whole system, nobody there | 20 jobs | **18 of 20** finish exactly as v3 does without the safety feature; 2 more finish with one short stop (0.1 to 0.4 s off v3's time). **19 of 20** loaded and balanced; the 20th fails in v3 too |

## Not done

- **The closed-loop test fails.** In 3 of 295 counted reaches the person's sleeved arm came up to 4 cm inside the
  stop distance while the hand stayed outside it; the detector measures from the hand only, so the stop came late
  or not at all (no touch). The fix is to measure from the whole arm, with no retraining. And 60 of the 295 were
  hands first seen already too close (the camera's blind spot at the bench edge); a second camera is the likely
  fix.
- **Partly hidden hands.** 10 of 97 missed on the sealed set (fully visible: 4 of 3,152). Not claimed; a finding.
- **The release rules have no margin.** v5 fails the count rules against v4 by 2 pictures; the new paired test
  shows that is chance. Margins should be decided before the next version.
- **Not in phase 1:** robustness tests (glare, a moved camera, depth faults), fault injection in jobs, the label
  review, filling the technical file's W boxes and the Package 1 review, the sample report and the short video.
- **One job stopped by a speed limit (seed 7, 1 Dec; again on 7 Dec, F-5).** Cause found 7 Dec: v3's own Step 4
  sends a step in joint 3 when it slides a tube into the rotor (most likely its jam retry, 15 mm in one step). The
  safety layer is right to stop it; a fix belongs in v3 ([3.3](3-testing/3.3-package-3-results.md), F-5).
- **Stopping at a bad moment.** A stop in the middle of a pour or while pushing a tube in can spoil the job.
  It is never unsafe, but it costs jobs.
- **Only in simulation.** The real camera, the real arm's stopping time and a real floor scanner are not
  tested. That needs the real machine.
