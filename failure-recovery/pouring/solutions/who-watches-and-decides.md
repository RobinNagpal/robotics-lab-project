# Pouring: who watches, and who decides

This is a plan. Nothing is built yet. The failures it deals with are in [failures](../failures.md). The decisions
for each failure are in [rules and fixes](rules-and-fixes.md).

## In short

- **The arm does not decide anything.** It only moves.
- **The pouring model does not decide either.** It only says how much to tilt next.
- Small helpers, called **watchers**, measure things and say "OK" or "something is wrong".
- One **boss** (the supervisor) listens to the watchers and decides what to do. It is the **same boss as in the
  [moving-racks plan](../../moving-racks/solutions/who-watches-and-decides.md)**: a normal program with a fixed
  table of rules. It is not a learned model.
- **The rules are written by a person before the run**, not made up by the robot during the run. For each pour, a
  person fills in a short **job sheet**: the amount, how far from it is still OK, what liquid it is, and what may
  be done if too much goes in.
- **When in doubt, the boss stops.** It never guesses.

## Who does what

| Part | What it does | Does it decide? |
|---|---|---|
| **Arm** | Moves | No |
| **Pouring model** (a program first, later a learned model) | Says how much to tilt next | No |
| **Watchers** | Measure, and say "OK" or "something is wrong" | No |
| **Boss** | Reads the watchers and the job sheet, looks up its table, and acts | **Yes, during the run** |
| **A person, before the run** | Writes the job sheet and agrees the table | **Yes, in advance** |
| **A person, during the run** | Only when the boss calls them | Yes, for cases the table does not cover |

## The cameras and sensors

The same ones as in the [prevention plan](../../../failure-prevention/pouring/models-and-rules.md#the-cameras-and-sensors-we-need):

| Part | What it gives the watchers |
|---|---|
| **Overhead camera** (with depth) | Where every container is, and the tray and table around the pour |
| **Pour camera** | A side view of the target container: the liquid level |
| **Wrist camera** (with depth) | The held container in the fingers, its edge, and the opening below it |
| **Weighing scale** under the target container | How much liquid has gone in, in grams |
| **Touch sensors** on the fingers | A slip starting |
| **Finger opening** | Whether the fingers closed further (the container is slipping out, or gone) |
| **Tray with a leak sensor** | A signal as soon as liquid touches the tray |

## How the robot knows the level is over 80%

This is the question most failures come down to: **how much is in the target container right now?** Two parts
measure it, and a rule compares.

**An example.** The target container holds 10 mL. The job sheet says: pour 7 mL, the liquid is water.

1. **The container table** (written once, for each container type) says the container holds 10 mL. So 80% is
   8 mL. It also says how much liquid fills each height of the container, because many tubes are narrow at the
   bottom.
2. **The scale** read the empty container before the pour. Now it reads 8.3 g more. Water weighs 1 g for each mL
   (the job sheet gives this number for other liquids). So **8.3 mL went in: 83%**.
3. **The level model** reads the pour camera picture: the liquid is at a height that the container table turns
   into **8.2 mL: 82%**.
4. **The agree check** (a rule): 83% and 82% are close enough, so the boss trusts them. If they were far apart, the
   boss would trust neither (see failure 6 in [rules and fixes](rules-and-fixes.md)).
5. **The boss compares** with the job sheet and the fixed limits: 83% is over the 80% maximum. It looks up "over
   the maximum fill" in its table and acts.

**When this is measured:**

- **all the time during the pour**, many times a second, so the robot can stop in time;
- **once more after the pour**, when everything is still. The scale needs about a second to settle, so this is the
  number that counts.

## The watchers

They only look. They never move the arm. Each one tells the boss "OK" or "something is wrong".

| Watcher | When it works | What it asks | What it is | Also used in prevention? |
|---|---|---|---|---|
| **Amount watcher** | During and after the pour | How much has gone in? Do the camera and the scale agree? | Scale + level model + agree rule | Yes: it controls the pour |
| **Fill limit check** | During and after the pour | Is it over the target? Over 80%? Over 90%? | A simple compare with the job sheet | No |
| **Tube-in-fingers check** | From picking until putting back | Did the container turn or slide in the fingers? | Vision model on the wrist camera, plus the finger opening | Yes: after picking |
| **Edge-and-opening check** | While pouring | Is the edge still over the opening? How far off? | Vision model (keypoints) on the wrist camera | Yes: the arm follows small drifts |
| **Slip model** | While pouring | Is a slip still going on, even after squeezing harder? | Learned model on the touch sensors | Yes: it squeezes harder |
| **Leak sensor** | All the time | Is there liquid in the tray? | Sensor | No |
| **Before/after check** | Before and after each pour | Is anything new on the tray, the table or the containers next to the target? Did the level in any **other** container change? | A simple picture compare, plus the level model | No |
| **Missing liquid check** | After the pour | The held container lost some liquid, and the target gained some. Is the difference too big? The difference is what spilled. | Level model on both containers, plus the scale. Rough. | No |
| **Placing check** | After putting the held container back | Is it upright, and in its place? | Vision model, from moving racks | No |
| **Timer** | While pouring | Is this taking too long? (For example nothing comes out: the held container is empty, or its lid is on.) | A simple count | No |
| **Try counter** | All the time | How many tries for this pour so far? | A simple count | No |

**"I am alive".** A watcher that stops sending messages is treated as **wrong**, as in the moving-racks plan. The
boss never assumes "no news is good news".

## The boss

### What it knows

- **The job sheet** for this pour (see [rules and fixes](rules-and-fixes.md#who-writes-the-decisions-and-when)).
- **Which step the robot is in:**

  ```
  picking → carrying → lining up → tilting → pouring → stopping → checking → putting back → done
  ```

- **The same message means different things in different steps.** For example, "the level in the target
  container rises":
  - while pouring: normal;
  - while carrying or lining up: liquid jumped out of the held container before the pour started.

### How it gets the watchers' values

Short messages, like this:

```
from:      fill limit check
says:      wrong
what:      83% full, maximum is 80%
how sure:  0.95
time:      14:12:07.500
```

### How it decides

It looks up **the current step and the message** in its table. Some rows:

| Step | Message | What the boss does |
|---|---|---|
| Any | A person in the work area | The safety system stops the arm (safety function). Then case D below |
| Any | No container in the fingers | The container fell: stop everything |
| Any | A watcher went quiet, or gave numbers that cannot be true | Make it safe, then stop everything |
| Carrying, lining up | The target's level rises, or the tray is wet | Liquid jumped out early: hold still, then check the spill |
| Pouring | The container turned or slid in the fingers | Make it safe, then grip again (case A) |
| Pouring | The edge is more than about 3 mm from the opening | Make it safe, line up again, go on |
| Pouring | The camera and the scale disagree more and more | Make it safe, then measure again when still |
| Pouring | Over 80% | Make it safe at once |
| Pouring | Timer: nothing comes out | Turn upright, then check the held container |
| Checking | Too little | Top up (at most 2 times) |
| Checking | Inside the allowed range | Carry on |
| Checking | Too much | Look at the job sheet (case B) |
| Checking | A spill | Look at the job sheet (case C) |
| Checking | The level in another container changed | A silent failure caught: mark both containers |
| Any | The try counter is full | Mark the sample, put it aside, carry on with the next one |
| **Any** | **Anything not in this table** | **Stop everything** |

**"Make it safe"** always means the same few moves: stop tilting, turn the container upright quickly, and hold
still. See [rules and fixes](rules-and-fixes.md#first-always-make-it-safe).

**Order of importance.** If two messages come at the same time, the boss does the **stronger** action: safety
first, then the hard lines, then problems with one sample.

## How the boss stops the pour

As in the moving-racks plan, every tilt from the pouring model goes **through the boss** before it reaches the
arm:

```
 Pouring model ──tilt──▶ ┌────────┐ ──tilt──▶ Arm
                         │  Boss  │
 Watchers ── messages ─▶ │        │ ◀── job sheet
                         └────────┘
```

- **All OK:** the boss passes each tilt to the arm.
- **Something is wrong:** the boss stops passing the tilts on, and sends its own moves: stop tilting, turn
  upright, hold still.
- **To finish the pour later** (a top-up), the boss starts the pouring model again as a new, small job: "pour
  0.5 mL more". The model does not know it is a second try.
- **One thing training must include:** the pouring model must practise small top-ups and pours from a container
  that is already partly empty. Otherwise these would be new to it.

## Case A: the container turns in the fingers during the pour

| Step | What happens | Who acts |
|---|---|---|
| 1 | The weight moves to the edge. The container starts to slide. The slip model feels it, and the robot squeezes harder. | Prevention: the slip model |
| 2 | It keeps turning: 6° compared with just after picking. | Tube-in-fingers check: "wrong: turned 6°" |
| 3 | The boss looks up "pouring" + "turned in the fingers": make it safe. | Boss: stop tilting, turn upright quickly, hold still |
| 4 | When everything is still, the boss reads the watchers: 4.1 mL went in (planned 7 mL), the tray is dry. | Amount watcher, leak sensor |
| 5 | Nothing is lost yet, and this can be fixed. The robot puts the held container down upright, and grips it again at the right height. This is try 1 of 2. | Boss |
| 6 | Line up again, and pour the rest: "pour 2.9 mL more". | Pouring model, as a new small job |
| 7 | Check: 7.0 mL, inside the allowed range. Carry on. | Amount watcher, boss |

## Case B: too much is found after the pour (85%)

The target container holds 10 mL. The job sheet says: pour 7 mL, allowed range 6.8 to 7.2 mL.

| Step | What happens | Who acts |
|---|---|---|
| 1 | The pour ends. A sudden rush at the end let extra liquid out. | |
| 2 | After a second, the scale says 8.5 g, and the level model says 8.4 mL. They agree: **85%**. | Amount watcher |
| 3 | Two problems: over the allowed range (too much for the sample), **and** over the 80% maximum (risky to move). | Fill limit check: "wrong: 85%" |
| 4 | The boss reads the job sheet: **was the target empty before?** and **may extra liquid be poured off?** | Boss |
| 5a | Target was empty, the liquid is water, pouring off is allowed: the arm puts the held container back, picks up the **target** container, and pours the extra 1.5 mL into the **waste container**, never back into the held container. Check again. | Boss, then the pouring model |
| 5b | Target already had another liquid in it (a mix): pouring off does not fix the mix. Mark the sample "too much", carry it slowly and upright to the spare holder, and carry on with the others. | Boss |
| 5c | The job sheet says nothing: mark it and put it aside. Over 90% would be different: do not move it at all, and call a person. | Boss |

Why never back into the held container: see [rules and fixes](rules-and-fixes.md#too-much-what-to-do-with-the-extra).

## Case C: a small spill (about 1%)

| Step | What happens | Who acts |
|---|---|---|
| 1 | A drop runs down the outside of the held container and falls. | |
| 2 | The leak sensor says "wet". The before/after check sees a small new spot in the tray, and nothing new on the table or on other containers. | Leak sensor, before/after check |
| 3 | The amount in the target is 6.9 mL: inside the allowed range. | Amount watcher |
| 4 | The boss reads the job sheet: the liquid is **harmless** (a buffer). The spill is smaller than the "small spill" limit. | Boss |
| 5 | **Carry on.** Write it down. The tray is cleaned at the end of the run. | Boss |

The same drop with a **different answer** at step 2 or 4:

- it fell **into an open container next to the target**: that container is now suspect too. Mark it, and carry on
  with the others;
- the liquid is **harmful** (for example blood): stop everything and call a person, who cleans it the lab's way;
- it was **bigger** than the small-spill limit: stop everything. Something is wrong with the pour itself.

## Case D: the arm stops in the middle of a pour

| Step | What happens | Who acts |
|---|---|---|
| 1 | A person reaches in. The arm stops, with the container tilted. | Safety system (not the boss) |
| 2 | The boss marks this pour as **interrupted**. | Boss |
| 3 | When the arm may move again, the boss **does not go on with the old pour** as if nothing happened. It turns the container upright first. | Boss |
| 4 | It measures: how much went in, any spill, is the container still held right, is the target still in place? | Watchers |
| 5 | All fine: finish the pour as a top-up. Anything wrong: the rules for that failure. | Boss |

If the **power was cut**, the arm may have dropped and tilted the container more. Then a person must check before
the robot moves again.

## When the boss cannot decide

The same answers as in the
[moving-racks plan](../../moving-racks/solutions/who-watches-and-decides.md#when-the-boss-cannot-decide):

| Case | Example | What happens |
|---|---|---|
| **Something not in the table** | A message nobody expected | Stop everything. Never guess. |
| **The job sheet does not say** | Too much went in, and the sheet says nothing about pouring off | Mark the sample and put it aside. Never improvise a fix that cannot be undone. |
| **Watchers disagree** | The scale says 7.0 mL, the camera says 7.8 mL | Wait, measure again. Still different: the robot does not know the amount. Mark the sample. |
| **The same problem keeps coming back** | 3 of the last 10 pours spilled | Stop everything. Something bigger is wrong. |
| **The boss itself breaks** | Its program freezes | The arm stops by itself (the *watchdog*). The safety system keeps working on its own. |

**What the boss can never catch:** something no watcher sees. For example, a drop that falls into an open
container where no camera looks. This is why the before/after check compares the levels of **all** nearby
containers, not only the target.
