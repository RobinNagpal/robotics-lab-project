# Details

The full working notes, written while building. Read the numbered overview pages first
([../2-solution/2.0-overview.md](../2-solution/2.0-overview.md)); each one links to the detail page it
summarises.

| Detail page | Summarised in | What it holds |
|---|---|---|
| [plan.md](plan.md) | [1. Problem statement](../1-problem-statement.md) | the original plan (26 Nov): goal, what we build, what we test, deliverables, risks |
| [build-steps.md](build-steps.md) | [2.0 Overview](../2-solution/2.0-overview.md#how-we-built-it) | the work split into phases and two parallel tracks, and which files each track owns |
| [camera-check.md](camera-check.md) | [2.1](../2-solution/2.1-simulation-environment.md), [2.2](../2-solution/2.2-safety-camera.md) | v3's overhead camera against the safety camera, the go / no-go pictures |
| [detector.md](detector.md) | [2.3 Hand detector](../2-solution/2.3-hand-detector.md) | the detector's approach: pictures, YOLO, the depth rule, known limits |
| [detector-results.md](detector-results.md) | [2.3 Hand detector](../2-solution/2.3-hand-detector.md) | every version's numbers (v1 to v5), per condition; the threshold procedure; the v5 exception |
| [safety-layer.md](safety-layer.md) | [2.4 Safety layer](../2-solution/2.4-safety-layer.md) | the guard, the watchdog, the normal layer, the log, the registry; the limits set; first results |
| [separation.md](separation.md) | [2.5 Stop distance](../2-solution/2.5-separation-and-floor-scanner.md) | the stop-distance formula term by term, the robot's outline, the gentle stop, the floor scanner, runs |
| [integration.md](integration.md) | [2.6 Whole system](../2-solution/2.6-whole-system-runs.md) | joining the two tracks, measuring contact, the gripper lock-up, the camera fault |
| [log-retention.md](log-retention.md) | [3.1 Test plan](../3-testing/3.1-test-plan.md) (P3-4, P3-5) | keeping the safety log a year and the version trace five years: size, storage, export, who |
| [progress-log.md](progress-log.md) | [0. Where we are](../0-where-we-are.md) | the day-by-day status notes of 30 November and 1 December |

Pictures used by these pages are in [`../figures/`](../figures/).
