# Where We Are (1 Dec 2026)

The robot does the whole job on its own, from finding the tubes to loading the centrifuge. On 20 test
scenes it balanced the rotor 19 times. Every step uses fixed code we wrote; no AI model has been trained
to move the arm yet.

## Done

| Step | What the robot does | Result |
|---|---|---|
| 0 Find | finds each tube in the racks and tells what it is | right on 20 of 20 scenes |
| 1 Weigh | weighs each sample on the balance | 60 of 60 weighed |
| 2 Plan | decides which hole each tube goes in | 100 of 100 plans right |
| 3 Fill | fills a tube with water to balance a sample with no partner, then caps it | 30 of 30 filled |
| 4 Load | puts each tube into its slanted hole in the rotor | 75 of 75 tubes in |
| 5 Report | checks the tubes are in and says whether the rotor is balanced | agrees with the true answer 20 of 20 |
| 6 Whole job | runs Steps 0 to 5 one after another | **19 of 20 balanced** |

Details: [Step 6 results](../step-6-whole-run/docs/results.md).

## Not done

- **Too much water.** In Step 3 the water sometimes comes out in a big rush. Once (scene 13) it overfilled
  the tube, so the rotor was not balanced.
- **Spilled water.** A little water spills on most scenes that need a water tube.
- **Closing the lid.** The arm can't reach it where the centrifuge stands now, so the lid is left open.
- **Gemini.** Google's AI was meant to find the tubes, plan and run the job. We ran out of free calls, so
  other tools do these jobs.
- **AI-driven arm.** We tried training one model (SmolVLA) for Step 1, but it hasn't worked yet (0 of 6).
  The bigger model (π0.5) needs a stronger computer than this Mac.
