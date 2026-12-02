# Step 6: The Whole Run (Overview)

**The job:** run Steps 0 to 5 one after another with no help. Each step uses only what the earlier steps
found: the tubes from Step 0, the weights from Step 1, the plan from Step 2, and so on.

**Where it is now:** done. On 20 test scenes, all 75 tubes were found, weighed, planned, filled, capped and
loaded, and **19 of 20 rotors are balanced**. The robot's own report agrees with the examiner on all 20. About
3.5 minutes per scene on this Mac.

![One scene from start to end](images/step6-strip.jpg)

*One scene (scene 1, an "odd one" job; this run ended 0.41 g out, balanced) from start to end: weighing a
sample, pouring water into the balance tube,
loading a tube, and the four tubes in the rotor at the end.*

## How we got here

1. **A fixed order, not Gemini.** The plan was for Gemini to run the job: call each step, decide what to do
   next, and fix failures. The Gemini key ran out of quota, so simple code calls the steps in order instead.
2. **First run (23 Nov): a stuck tube the robot missed.** Running the steps together found a problem no step had
   found alone: a tube stuck 12 mm short of the bottom, which the robot reported as fine. Two fixes: Step 4 now
   backs a stuck tube out and tries again, and Step 5 checks every tube with the rotor camera before it
   reports. Then **20 of 20**.
3. **Caps (24 Nov) and a flying water tube.** After balance tubes got caps, one scene blew up: a resting water
   tube suddenly flew off the table. The simulator puts objects at rest to "sleep", and a loose rack woke up
   together with all its tubes. Fix: the racks are now fixed to the table, so each tube sleeps and wakes on its
   own.
4. **Latest run (30 Nov): 19 of 20 balanced.** The miss, scene 13, is Step 3 pouring too much into a small
   balance tube (1.28 g over); the robot reports it as not balanced. Only 10 of 20 scenes had no ball spilled:
   the other 10 are the scenes that need balance tubes, where the pour spills a little.

## What it does when something goes wrong

- A tube stuck short of the bottom: backed out and slid in again (Step 4).
- A tube not seen fully in by the rotor camera: left out of the balance number and named in the report (Step 5).
- Too much water in a balance tube: not fixed (water cannot be taken back); reported as not balanced.

## Read more

- [Approach](../../step-6-whole-run/docs/approach.md): what runs in which order
- [Results](../../step-6-whole-run/docs/results.md): all 20 scenes, every problem found and its fix
