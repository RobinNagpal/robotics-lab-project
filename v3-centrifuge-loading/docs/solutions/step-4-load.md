# Step 4: Load the Rotor (Overview)

**The job:** put each tube into its planned hole, all the way to the bottom.

**Where it is now:** done. On 20 test jobs, all 75 tubes went in, with no water spilled and nothing knocked
over. The whole run also puts in 75 of 75.

![Sliding a tube into the rotor](images/step4-loading.jpg)

*The arm slides a tube into its hole at the hole's 35° slant (left: the front camera; right: the rotor
camera).*

## Why it is hard

The holes lean at 35° and leave less than 1 mm of room all round, so the tube must go in exactly along the
hole. Neighbouring caps are only 13 mm apart, so the fingers have very little room.

## How we got here

1. **Checking the grip first.** Before building anything, we checked every grip against every move of the job
   ([grip plan](../../grasp-plan/docs/results.md)). Two findings: the tube must be held **by its cap** (held
   lower, the fingertips would hit the rotor), and the fingers need **an empty hole beside** the one the tube
   goes into. So a full rotor cannot be loaded, and every job uses at most 4 tubes.
2. **The first test: the tube turned in the fingers.** Held by the cap and tilted, the tube slowly turned in the
   fingers, about 1.4° a second, however hard they squeezed. It still went in on 6 of 8 tries, but twice it
   jammed. The cause: the simulated finger pads had no grip against twisting. Real rubber pads do. We added
   that one missing number to the scene, and the tube then went in on **23 of 23 tries**, even when the arm was
   told the hole was up to 5 mm away from where it really is.
3. **Sliding in by feel.** The arm tilts the tube to the hole's angle, starts 10 to 20 cm back along the hole,
   and slides in slowly while the **wrist force sensor** watches. If the tube pushes back, the arm pauses so it
   can settle; near the bottom, a push back means it is all the way in, so the arm stops and lets go.
4. **The full test: 20 of 20 jobs, 75 of 75 tubes.** Balance tubes go in first, while both neighbours are
   empty.
5. **A stuck tube (found by the whole run).** One tube, 3° crooked in the fingers, got stuck 12 mm short of the
   bottom, and the robot thought it was in. Fix: if the slide keeps pausing, the arm pulls the tube back 15 mm,
   loosens its grip a little so the tube can straighten, and slides again (at most twice). Step 5 now also
   checks every tube with the rotor camera.

![A tube seated in its hole](../../step-4-load-rotor/docs/figures/insert-test-seated.png)

*A sample tube fully seated in its hole, from the first test.*

## What we planned but did not build

π0.5 was meant to carry the tube to the hole, with the last few centimetres still guided by the force sensor.
Not started: π0.5 needs a rented GPU (see [Step 1](step-1-weigh.md)).

## Read more

- [Approach](../../step-4-load-rotor/docs/approach.md): the moves, the grip, the loading order
- [Results](../../step-4-load-rotor/docs/results.md): 20 jobs, every tube, the stuck-tube fix
- [First physics test](../../step-4-load-rotor/docs/insert-test.md): the turning tube and the pad fix
