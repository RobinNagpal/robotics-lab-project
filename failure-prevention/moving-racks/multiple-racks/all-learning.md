# Several racks: learning for everything

Part of [Moving racks, part 2: several racks](../multiple-racks.md).

As for one rack, **one trained model** looks at the pictures and moves the arm (see
[one rack: learning](../one-rack/all-learning.md)).

## The new problem: the model does not know which rack is which

- **In pure all-learning there is only one model:** pictures in, arm movements out. It keeps no names and no map.
- **At the start that is fine:** the source has tubes and the destination is empty, so the picture shows which
  is which.
- **Midway it breaks:** if both racks now hold tubes and look the same, the picture cannot say which one was the
  source. The model only sees this moment, so it may place the tube in the wrong rack.

## The fix: vision names the racks, the model only moves

1. **The vision part names the racks**, with the same rules and tracker as the
   [vision way](vision-and-program.md): A = source, B = destination. It keeps the names as the racks move.
2. **The learned model does only the movement.** It does not understand "rack B", so the vision part **points**:
   it draws a small dot on the camera picture, on the target slot (for example B, slot 2).
3. **The model just goes to the dot.** In training, every picture has a dot where the teacher went, so it learns
   "go to the dot and pick or place there".

The dot is drawn only on the picture, by the software. Nothing is put on the real rack. Giving the slot's
position as two numbers instead of a dot works the same way.

| | Who names the racks | Who does the movement |
|---|---|---|
| Vision + program | Vision + tracker | A program |
| Vision + learning (this fix) | Vision + tracker | A learned model, going to the dot |
| Pure all-learning | Nobody; it fails with identical racks | The same model |

## Models

The same as for one rack: ACT, Diffusion Policy, DP3, Octo, SmolVLA, OpenVLA-OFT, π0.5, GR00T.
With the dot, a small model (Diffusion Policy, ACT, DP3) is enough.

## Training data

The same idea as for one rack: a teacher program does the job in the simulation and every frame is recorded.
What changes:

- **Two or three racks** in every episode, at random places, identical or different.
- **Contents change over the job:** a source emptying and a destination filling.
- **Moves of any rack:** one rack, several at once, and swaps.
- **The dot** on the target slot in every picture.

A rough size: **500-800 episodes**. Start smaller and add where the model fails.

## Rules still needed

- **Naming at the start:** the job's rule, then rack shape, then ask the operator.
- **Lost or extra racks:** stop; these are the loopholes in the [overview](../multiple-racks.md#loopholes-what-these-approaches-cannot-solve).
- **Rack taken away while the arm holds a tube:** hold, wait, park.
- **Safety:** force limits.

## Good and bad

- **Good:** following moving racks comes naturally.
- **Bad:**
  - With identical racks, the model needs help (the tracker) to know which is which.
  - It needs more data than for one rack.
  - It is harder to see why it failed.
