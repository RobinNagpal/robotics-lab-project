# Step 5: Close the Lid and Report (Overview)

**The job:** check every tube is fully in, close the lid, and say whether the rotor is balanced.

**Where it is now:** the check and the report are done; **the lid is left open**. The robot's report agrees
with the examiner (the true answer) on 20 of 20 scenes, within 0.011 g.

![Four tubes in the rotor](../../simulation-environment/images/rotor-loaded.png)

*The rotor camera looking into the centrifuge with four tubes in. Step 5 uses this camera's depth picture to
check each tube is all the way down.*

## How we got here

1. **The lid is out of reach.** The lid opens away from the arm, past upright, and its hinge is 83 cm from the
   arm's base. The arm reaches about 85 cm. Nothing about where or how it pushes changes that.
2. **Can the centrifuge stand somewhere else?** We tried turning it and moving it.
   - A first study said "turn it a quarter turn the other way". It was wrong: it put the fingers 1 cm too
     close to the lid and never checked loading. With the centrifuge turned that way, Step 4 failed all 20 jobs.
     We turned it back.
   - Redone properly, one layout does both jobs: turned a quarter turn (+90°) and 8 cm closer. But then the
     open lid hangs over the balance, unless a stop holds it at 85°, and Steps 1, 3 and 4 would all need rerunning.
3. **Decision (23 Nov): leave the lid open.** Step 5 became a report only. The lid is listed as not done.
4. **The report.** The robot works out the balance from what it knows itself: the weights it read (Steps 1 and
   3) and the holes it used. The examiner works out the same from the simulator's true weights. They agree on
   all 20 scenes.
5. **The camera check (added after the whole run).** In the first whole run a tube got stuck 12 mm short of the
   bottom, and the robot still reported "balanced". Now, before it reports, the robot looks with the rotor
   camera's depth picture: each tube's top must be within 3 mm of where a fully-in tube's top would be. A
   stuck tube is left out of the number and named in the report. On test scenes it measured tubes held 4, 8 and
   12 mm high as 4.4, 8.4 and 12.4 mm.

## What we planned but did not build

- Pushing the lid shut (out of reach, see above).
- Gemini taking a last look at the pictures ("is every hole loaded?"): the Gemini key ran out of quota.

## Read more

- [Approach](../../step-5-close-and-report/docs/approach.md): the report and the camera check
- [Results](../../step-5-close-and-report/docs/results.md): the report on 20 scenes, the camera check tests
- [Lid study](../../step-5-close-and-report/docs/lid-reach.md): every layout tried, and the options
