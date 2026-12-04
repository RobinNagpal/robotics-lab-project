# Step 2: Plan the Load (Overview)

**The job:** from the weights Step 1 read, decide which hole each tube goes in, whether balance tubes are
needed and how heavy each must be, and the order to load them.

**Where it is now:** done. A small **solver** (plain code, no AI) plans 100 of 100 test scenes right, in about
1.5 thousandths of a second each.

![The solver's plans for one scene of each job](images/plans.svg)

*The solver's plans for the first scene of each job. Tubes of nearly the same weight go opposite each other;
three equal tubes go a third of a circle apart; a sample with no partner gets a balance tube opposite it,
filled to its weight. The numbers in the circles are the loading order.*

## How we got here

1. **Balance is simple maths.** Each tube pulls outwards through its hole. Add the pulls together: if they
   nearly cancel (less than 1.0 g left), the rotor is balanced.
2. **Try every option.** With 6 holes and at most 5 tubes there are at most 720 ways to place them, so the
   solver simply tries them all and keeps the best. It adds a balance tube only when no placement of the
   samples alone is balanced. Samples are never changed; only balance tubes are filled.
3. **The gripper set a rule.** Before building any step, we checked every grip against every move
   ([grip plan](../../grasp-plan/docs/results.md)). The fingers need an empty hole beside the hole a tube goes
   into. So a full rotor of 6 cannot be loaded, every job uses at most 4 tubes, and the order matters: balance
   tubes go in first, while both their neighbours are empty.
4. **Two balance tubes can add up their errors.** If both are filled 0.5 g off in the same direction, the
   rotor can end up nearly 0.9 g out. So with two balance tubes Step 3 aims closer (0.3 g), and the second
   tube's target is worked out again from what the first really weighs.
5. **Caps (24 Nov).** Balance tubes now get a cap after filling, so the solver adds the cap's 2 g.

## What we planned but did not build

Gemini was meant to explain the plan in plain words ("samples 0 and 2 weigh the same, so they go opposite each
other..."), using the solver for the numbers. It was not built because the Gemini key ran out of quota. The
numbers would always have come from the solver: language models make mistakes with exact sums.

## Read more

- [Approach](../../step-2-plan/docs/approach.md): the rules and how the solver chooses
- [Results](../../step-2-plan/docs/results.md): 100 scenes, the numbers by job (measured before the caps)
