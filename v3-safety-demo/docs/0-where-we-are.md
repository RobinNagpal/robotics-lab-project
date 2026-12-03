# 0. Where We Are (3 Dec 2026)

The safety feature is built and works in the simulation. A camera on the ceiling watches the bench. When a
person's hand comes too close to the moving robot, the arm slows down or stops. A person reached in 96 times
during real jobs, and the robot never touched them while it was moving. The testing for notified bodies,
which is the reason we built all this, has a written plan but has not started yet.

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
| Whole system, nobody there | 20 jobs | **18 of 20** finish exactly as v3 does without the safety feature; 2 more finish with one short stop (0.1 to 0.4 s off v3's time). **19 of 20** loaded and balanced; the 20th fails in v3 too |

## Not done

- **The tests for notified bodies.** The plan is written ([3.1 Test plan](3-testing/3.1-test-plan.md)), but
  none of the three test packages has been run. The manufacturer file is a skeleton (outside git); the
  sample report and the short video are not started.
- **One job stopped by a speed limit.** In one test job (seed 7), just after a slow-down, v3 asked one joint
  to turn a little faster than our limit, so the safety layer stopped the job. The arm's real speed was
  low. We have not looked into why.
- **Stopping at a bad moment.** A stop in the middle of a pour or while pushing a tube in can spoil the job.
  It is never unsafe, but it costs jobs.
- **What the camera can't see.** Near the bench's edge, a hand is sometimes already close to the robot when
  the camera first sees it, and a hand hidden under the arm can't be seen at all. A second camera would
  help.
- **Only in simulation.** The real camera, the real arm's stopping time and a real floor scanner are not
  tested. That needs the real machine.
