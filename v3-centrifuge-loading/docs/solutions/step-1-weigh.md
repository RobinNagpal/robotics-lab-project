# Step 1: Weigh Each Sample (Overview)

**The job:** for each sample, pick it up from its rack cell by the cap, stand it on the balance, read the
weight, and put it back in its cell.

**Where it is now:** done with a **programmed** arm: 60 of 60 samples weighed and put back, each reading within
0.002 g (median) of the true weight. A **learned** arm (SmolVLA) was tried once and failed all 6 tries.

![Weighing a sample](images/step1-weighing.jpg)

*The arm has stood a sample on the balance (left: the front camera; right: the wrist camera).*

## How the robot knows the weight

The balance tells it. The balance measures how hard the tube presses on its pan and gives a number in grams,
to 0.01 g, like a kitchen scale. The robot gets that number directly, as a lab robot gets it from a balance
plugged into its computer. It does not read the display with a camera, and the arm does not feel the weight.
The number flickers a little (the balls inside never lie perfectly still), so the robot averages it over a
tenth of a second, like a real balance does, and takes it once it stays steady for half a second.

## How we got here

1. **The programmed arm.** Every move is a straight line. The code works out the joint angles for each small
   piece of the line, and checks first that nothing will be hit. If something would be, the arm refuses and
   stays still.
2. **The first full test gave 40 of 60.** On some scenes tubes were flung across the bench. Two scenes tried by
   hand had worked, so luck had hidden the problem. Three causes, three fixes:
   - The fingers **squeezed the round cap too hard** (4 mm past its width). In the simulator that slowly spun the
     tube until it jumped. Now they squeeze 2 mm.
   - The scene **started with tubes "asleep"** and slightly sunk into the rack; the first touch woke them all at
     once and they jumped. Now the scene settles for 1.5 s first.
   - The fingers **came down fully open** and nearly touched a neighbouring cap. Now they open only to 45 mm.
   After the fixes: **60 of 60**.
3. **What a programmed arm cannot do.** We moved the sample rack and the balance a few centimetres. The
   programmed arm weighed 0 of 60: it goes where the layout says, finds no tube there, and safely refuses to
   move. A learned arm that steers by its cameras could cope. That is the main reason to try one.
4. **Recording lessons for a learned arm.** The programmed arm did the job 120 times while we recorded its
   camera pictures and moves (some runs with small nudges, so the model also sees how to recover).
5. **SmolVLA (tried).** SmolVLA is a small AI model from Hugging Face that looks at pictures, reads a sentence
   ("put the red sample tube in the balance holder") and moves the arm. We trained it for 2 hours on this Mac.
   It learned where to go, but not how to grip well: twice it picked a tube up, but it never put one down in
   the right place. **0 of 6.** It needs much more training.
6. **π0.5 (not started).** The bigger model we planned needs a GPU with 48 GB of memory, which means renting one
   (about $2 an hour). It waits for cloud credits.

![SmolVLA on a test scene](../../step-1-weigh/docs/figures/smolvla-test-seed1-to-holder.jpg)

*SmolVLA on a test scene (every 5 seconds, left to right): it hovers over the right tube for 40 seconds but
never grips it.*

## Read more

- [Approach](../../step-1-weigh/docs/approach.md): the moves, the grip, the plan for learned models
- [Results](../../step-1-weigh/docs/results.md): 60 of 60, the fixes, the moved-bench test
- [Dataset](../../step-1-weigh/docs/dataset.md): the 120 recorded lessons
- [SmolVLA's first run](../../step-1-weigh/docs/smolvla-first-run.md): training and what went wrong
