# 0. Where We Are (7 Dec 2026)

The safety feature is built and works in the simulation. A camera on the ceiling watches the bench. When a
person's hand comes too close to the moving robot, the arm slows down or stops. **The testing for notified bodies
is done too**: the ML tests on a sealed test set, the "break it on purpose" tests, a review of the technical file
as an inspector would read it, and a sample test report. Only the short video is left.

## Done

| Part | What it does | Result |
|---|---|---|
| Person in the scene | a simulated arm and hand that reaches into the bench at random | v3's physics and cameras unchanged (tested) |
| Safety camera | a colour + depth camera on the ceiling | sees the whole area round the robot, except a strip at the bench edge |
| Hand detector (YOLO v5) | finds hands in the camera's picture | on the sealed test set: misses at most 0.75% of hands close to the robot; 0 false alarms in 7,272 empty-bench pictures |
| Safety layer | slows, holds or stops the arm; watchdog; speed limits; signed log; signed model list (with the data fingerprints and the stop-distance settings) | 132 unit tests pass |
| Stop distance and gentle stop | how close a hand may come, worked out from how fast the system reacts and stops | every stop finished in the time allowed |
| Floor scanner | slows the arm as soon as someone steps up to the bench | fixed the one touch we had without it |
| Whole system, nobody there | 20 jobs | the same as v3 without the safety feature (re-run with today's code); 19 of 20 loaded and balanced, the 20th fails in v3 too |
| **ML tests** ([3.2](3-testing/3.2-phase-1-results.md)) | v5 measured once on 7,650 new pictures and 12 new jobs, under a procedure signed first | picture test and nobody-there test **pass**; closed loop **fails**: 3 late stops in 295 counted reaches (no touch), 60 hands first seen too close |
| **"Break it on purpose" tests** ([3.3](3-testing/3.3-package-3-results.md)) | camera, detector and emergency-stop faults injected in real jobs with a person reaching in | **450 of 450** handled safely; a detector giving random answers never made the robot faster or move outside its area |
| **Technical file review** ([3.4](3-testing/3.4-package-1-review.md)) | the technical file read as an inspector would, claims checked in the code | the "frozen model" claim holds; 45 gaps, most need the real machine or the manufacturer |
| **Technical file and sample report** ([3.5](3-testing/3.5-sample-test-report.md)) | the manufacturer's document (Word, Rev 0.5) and the report a testing lab would write | written, with all results and findings F-1 to F-7 |

## Not done

- **The short video.** Its form (one video or several) is still to be agreed.
- **Weaknesses declared, not fixed** (we decided not to retrain or make new pictures):
  - the person's arm inside the stop distance with the hand outside: the detector looks at hands only (F-1);
  - hands first seen already too close at the bench edge (F-2); a second camera is the likely fix;
  - partly hidden hands: 10 of 97 missed (F-3);
  - the release rules have no margin for chance (F-4);
  - v3's own program sometimes moves one joint in a jump while loading the rotor, and the speed limit stops the job
    (F-5); many stops can make v3's task give up (F-6); after an emergency-stop reset the robot can be stopped
    again at once (F-7). All three are safe.
- **Left on purpose:** robustness tests (glare, a moved camera, depth faults), a few fault tests, and some small
  items in the technical file (for example switching off the AI framework's network features).
- **Only in simulation.** The real camera, the real arm's stopping time and a real floor scanner are not
  tested. That needs the real machine.
