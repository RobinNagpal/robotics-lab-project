# Failures: how companies deal with them in general

This page is general: it is not about one problem. It says how companies and research groups usually find
failures and react to them, including failures that nobody planned for.

## The main idea

Nobody can list every failure a robot might have. So companies do two things:

1. **Notice that something is not normal**, without needing to know what went wrong.
2. **React to every failure in the same fixed order**, whatever caused it.

This way, a failure nobody thought of is still noticed, and still gets a safe reaction.

## Part 1: How to notice a failure

| Way | How it works | Used today? |
|---|---|---|
| **Check the result after each step** | After each step, check that the result is what it should be. For example, after placing a tube: is it at the right depth, upright, in the right slot? The robot does not need to know *why* it failed, only that the result is wrong. | Yes, standard in industry |
| **Limits and timers** | Stop or warn when a reading goes past a set value: force too high, a step taking too long, the arm too far from where it should be. | Yes, standard in industry |
| **"Not like normal" detector** | A model learns what successful runs look like (force readings, camera pictures). When a run looks different from all of them, it raises an alarm. It only needs successful runs to learn from, no examples of failures. | Newer, from research |
| **The model knows it is unsure** | If the robot's model cannot decide between options, it asks for help instead of guessing. | Newer, from research |
| **A vision-language model watches** | A model like Gemini looks at the camera picture and answers "did this step go right? If not, why?" It takes a few seconds, so it is used between steps, not during fast moves. | Newer, from research |

## Part 2: What to do when something is wrong

Companies react in a fixed order, from mild to strong:

1. **Hold still.**
   - The arm stops but keeps its power and its position, and keeps holding what it has.
   - This is a *pause*, not an emergency stop.
   - Robot safety standards name the kinds of stop:
     - **Category 2:** stop and hold, with the power on. Used for "something is off".
     - **Category 0 and 1:** cut the power. Used for safety, for example a person in the way.
2. **Try again by itself, a limited number of times**, for example once or twice.
   - Only for steps that are safe to repeat. Lab steps are of three kinds:
     - **safe to repeat:** for example, looking again;
     - **can be undone:** for example, pulling a tube out and placing it again;
     - **cannot be undone:** for example, liquid that has already been poured.
   - Steps that cannot be undone are never repeated automatically.
3. **Use a known fix**, if the failure is a known one: for example, pull the tube out and place it again, or grip
   it again.
4. **Put things in a safe place and carry on with the rest.**
   - For example: put the tube in a spare holder, mark that sample "needs checking", and go on with the other
     samples.
   - Lab scheduling software often works this way: one bad sample should not stop the whole run.
5. **Call a person.**

## Part 3: When to stop and call a person

The usual reasons:

- **A safety limit was reached** (force, collision): always stop.
- **The same step failed again and again**: for example, after 2 tries.
- **The robot is unsure, and the next step cannot be undone.** For example, it is not sure which rack is the
  right one, and a wrong choice would spoil a sample.
- **What the robot sees does not match what it expects**: a rack is missing, or a slot that should be empty has
  something in it.
- **A step takes much longer than normal.**

**A simple rule:**

| The robot is unsure, and the next step... | Then |
|---|---|
| ...is safe to repeat or can be undone | Try again |
| ...cannot be undone | Stop and ask |

## Part 4: How a person is told, even when nobody is in the room

**A light on the robot.**
- Many robots have a *stack light*: a small tower of coloured lights, often with a buzzer.
- The usual colours:
  - green: running;
  - yellow: warning;
  - red: fault;
  - blue: a person needs to do something.
- This only helps if someone is nearby.

**A message to a phone or computer.**
- Lab scheduling software can send email, chat messages (for example Slack), sounds and stack-light signals.
- Urgent problems can be sent by SMS or a phone call to the person who is on duty, for example at night.

**What the message says:**
- what went wrong, and where: which rack, which slot, which sample;
- what the robot is doing now: holding a tube, or stopped in a safe place;
- a photo or a short video;
- what it needs from the person: try again, skip this sample, or stop the run.

**If nobody answers:**
- After a set time, the message goes to the next person.
- Meanwhile, the robot **stays in a safe place**. It never waits halfway through a step, for example with a tube
  half in a hole.

**A known trap.** Some lab software, by default, pauses on an error and waits for someone to click a button.
During the night, the run then sits still until the morning. So the robot must always get to a safe place
**first**, and only then wait.

**One place for all alarms.** In bigger labs, every machine sends its alarms to the lab's main software, so people
see all problems in one place. There are standards for this, so machines from different makers can do it the
same way.

## Part 5: Other ways to deal with unknown failures

**A helper far away.**
- One person watches many robots from a screen.
- When a robot is stuck, the person looks through its camera and clicks or picks the answer. Some can also steer
  the robot remotely.
- Warehouses do this. Each answer is also saved and used to train the robot later.

**Teach the robot to recover.**
- In the simulation, the robot is pushed into failures on purpose.
- The way out of each failure is recorded and added to the training examples.
- In some systems, a vision-language model watches and tells the robot in words what to correct.

**Look more before fixing.**
- When unsure, the robot first finds out more: it looks from another camera, or gently feels with the force
  sensor.
- Only then does it decide how to fix the problem.

**Learn from every failure.**
- Every failure, and every fix a person makes, is saved.
- The robot is trained again with them, so an unknown failure becomes a known one.
- Over time, fewer and fewer failures are unknown.

**When in doubt, do what is always safe.** For example: stop pushing, hold still, and do not let go of a tube
unless it is fully in place.
