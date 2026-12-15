# Pouring: rules and fixes

This is a plan. Nothing is built yet. The failures are in [failures](../failures.md). Who notices them and who
decides is in [who watches, and who decides](who-watches-and-decides.md).

## In short

- **First, always make it safe:** stop tilting, turn the container upright quickly, hold still.
- **Then measure the damage:** how much went in, how much spilled, where it landed.
- **Then follow the rules written in advance.** The robot never makes up a fix.
- **Liquid is never poured back** into the container it came from.
- **A problem with one sample:** mark it, put it aside, and carry on with the others.
- **A problem that is harmful, or a doubt about the whole system:** stop everything and call a person.

## Who writes the decisions, and when

The robot does not decide by itself whether 1% spilled is OK, or what to do with 85%. **A person who knows the lab
work decides this before the run**, and writes it in a **job sheet** for each pour. Lab machines work the same
way: for each kind of error, the method says in advance whether to stop, try again, skip that sample, or carry on
and mark it.

| On the job sheet | Example |
|---|---|
| Target amount | 7 mL |
| Allowed range (how far from the target is still OK) | 6.8 to 7.2 mL |
| The liquid, and its weight per mL | Water, 1 g per mL |
| Is the liquid harmful? | No (water or buffer). Yes for blood, or anything that can infect or burn. |
| Was the target container empty before? | Yes |
| May extra liquid be poured off into waste? | Yes |
| Is there enough liquid left to redo the pour? | No |

The **fixed limits** do not change from job to job. They are in the program:

| Limit | Example value |
|---|---|
| Maximum fill (safe to carry as normal) | 80% |
| Hard maximum (do not move it at all) | 90% |
| Small spill limit | 2% of the amount poured |
| Tries for one pour | 2 |
| Top-ups for one pour | 2 |
| Problems in a row before stopping everything | 3 of the last 10 pours |

All values are examples. The real values must be agreed with the lab and measured.

**Same robot, different job sheet, different decisions.** For a water balance tube, the boss pours off extra
water. For a patient sample, the same boss marks it and calls a person.

## First, always: make it safe

Whatever went wrong, the boss does this first:

1. **Stop tilting.**
2. **Turn the container upright quickly.** A slow turn lets more liquid out.
3. If the edge is still over the opening, **wait there a moment**, so the last drop falls inside. If not, wait over
   the tray.
4. **Hold still**, and keep holding the container.

**Never:** leave a container tilted while deciding, or let go of a container that still has liquid in it (unless
it is standing in a holder).

## Then: measure the damage

When everything is still (about a second, so the scale settles), the boss asks three things:

1. **How much is in the target container now?** (scale and level model)
2. **Did anything spill, and where?** (leak sensor, before/after check)
3. **Is anything wet that should be dry?** The outside of the held container, or the fingers. A wet container
   slips more easily. If so, grip it again before carrying it, and carry it extra slowly.

## The steps the boss follows

From mild to strong:

1. **Make it safe.**
2. **Measure the damage.**
3. **Small, and inside the allowed range:** carry on, and write it down.
4. **A known fix:** top up, line up again, or grip again. Only for things that can be fixed.
5. **Mark the sample "needs checking", put it aside, and carry on** with the others.
6. **Stop everything and call a person**, if one of the hard lines below is crossed.

## Can it be undone?

| Kind | Example | What the boss may do |
|---|---|---|
| **Safe to repeat** | Measuring again, looking again | Repeat it |
| **Can be fixed** | Too little went in: top up. The grip moved: grip again. The edge drifted: line up again. | Fix it, at most 2 times |
| **Cannot be undone** | Too much in a mix. A spill. Liquid in the wrong container. | Never try to fix it by itself, unless the job sheet allows it. Mark it, or stop. |

## The amount: two different checks

People often mix these up. They are two different things:

- **The allowed range** is about the **sample**: is the amount right for the lab work?
- **The 80% maximum** is about **safety**: can the container be carried, closed or spun without spilling?

**Check 1: is the sample right?**

| Amount | What the boss does |
|---|---|
| Below the allowed range | Top up in small amounts, if the held container has enough. If not: mark it "too little" |
| Inside the allowed range | Carry on |
| Above the allowed range | See [too much](#too-much-what-to-do-with-the-extra) below |

**Check 2: is it safe to move?**

| Fill | What the boss does |
|---|---|
| Up to 80% | Normal |
| 80% to 90% | Mark it. Carry it extra slowly and upright, or close it first if it has a lid |
| Over 90% | **Do not move it.** Pour off the extra if the job sheet allows it. If not, call a person |

## Too much: what to do with the extra

**Never pour it back into the container it came from.** Labs have this as a basic rule: never put unused liquid
back into the stock. Three reasons:

- the liquid may have picked up something from the target container, and it would spoil **all** the liquid left;
- pouring back is **one more pour**, with all the same risks, often from a thin container;
- nobody can tell afterwards what is in the stock.

What to do instead depends on **what was in the target container before**:

| Before the pour | What the boss does |
|---|---|
| **Empty** (the pour only splits a liquid) | The liquid is the same everywhere, so taking some out does no harm. If the job sheet allows it: pick up the target container and pour the extra into the **waste container**. Then check again. |
| **Already had another liquid** (a mix) | The mix is now wrong, and pouring some off does not fix it. If there is enough liquid, redo the pour in a new container. If not, mark it "too much" and put it aside. |
| **Water used only for its weight** (for example to balance a centrifuge) | Easy: pour off water into waste until the weight is right. |

**Our robot cannot suck liquid up**, like a pipette. It can only tilt. So "pour off the extra" means one more pour,
from the target container into waste. This is fine for a sturdy container and a harmless liquid. For a thin, full
tube or a precious sample, a person should do it.

**If the job sheet says nothing:** mark it and put it aside. Over 90%: do not move it, call a person.

## A spill: carry on, or stop?

The size of the spill matters less than **where it landed** and **what the liquid is**:

| Question | Answer → what the boss does |
|---|---|
| **Where did it land?** | In the tray → OK, clean it at the end of the run. On the table → it must be cleaned: mark it, carry on only if it is small and harmless. **Into or onto another open container** → that container is suspect too: mark it. |
| **What is the liquid?** | Harmless (water, buffer) → may carry on. **Harmful** (blood, anything that can infect or burn) → **stop everything** and call a person, who cleans it the lab's way. |
| **How big?** | Smaller than the small-spill limit → may carry on. **Bigger** → stop everything: something is wrong with the pour itself. |
| **Is the amount still right?** | Inside the allowed range → OK. Too little → top up. |

**So, for the question "1-2% spilled, stop or carry on?":** if it landed in the tray, the liquid is harmless, and
the amount in the target is still inside the allowed range, **carry on** and write it down. The whole run does not
stop for a harmless drop. But the same drop landing in a neighbouring open tube, or a drop of blood, gets a
different answer.

## Hard lines: stop everything

For these there is no trying again. The robot makes it safe, puts down the held container if it can do so safely,
moves the arm to its safe home position, turns the warning light red, and sends a message to a person.

1. **A person comes into the work area.** (The safety system already does this.)
2. **A harmful liquid is outside a container.**
3. **A container fell or broke.**
4. **A big spill**, larger than the small-spill limit, even of a harmless liquid.
5. **A container is over 90%**, and the job sheet does not allow pouring off.
6. **The robot does not know how much went in**, and measuring again does not help.
7. **Problems keep happening:** for example, 3 of the last 10 pours had a problem. Then something bigger is
   wrong: a camera moved, the scale is broken, or the liquid is not what the job sheet says.
8. **A sensor or a camera stops working,** or gives numbers that cannot be true.
9. **There is no safe place to put a sample aside:** the spare holder is full.
10. **The power was cut during a pour.**

## Each failure: how we notice it, and how we fix it

### 1. Too much went in

- **How we notice:** the amount watcher, during the pour and once more after it (see
  [how the robot knows the level is over 80%](who-watches-and-decides.md#how-the-robot-knows-the-level-is-over-80)).
- **Fix:** the two checks [above](#the-amount-two-different-checks), and [too much](#too-much-what-to-do-with-the-extra).

### 2. Too little went in

- **How we notice:** the amount watcher, after the pour.
- **Fix:** top up in small amounts, at most 2 times. Not enough liquid left in the held container: mark it "too
  little".

### 3. A small spill

- **How we notice** (any one is enough):
  - the leak sensor in the tray;
  - the before/after check sees something new on the tray, the table or nearby containers;
  - the missing liquid check: the held container lost more than the target gained.
- **Fix:** see [a spill](#a-spill-carry-on-or-stop).

### 4. The held container turns or slides in the fingers

- **How we notice:** the tube-in-fingers check (turned more than about 5°, or slid more than about 2 mm). The
  finger opening changes. The slip model keeps feeling a slip, even after squeezing harder.
- **Fix:** make it safe and measure. If nothing spilled: put the container down upright, grip it again, line up
  again, and pour the rest as a top-up. This counts as one try. If it spilled: also see [a spill](#a-spill-carry-on-or-stop).

### 5. The edge moves away from the opening

- **How we notice:** the edge-and-opening check (more than about 3 mm). The overhead camera sees that the target
  container moved.
- **Fix:** make it safe and measure. If the target container moved, check it again as before the pour (in place,
  straight). Then line up again and pour the rest. If the target container fell: hard line 3.

### 6. The robot no longer knows how much has gone in

- **How we notice:** the camera and the scale disagree more and more, or one of them stops sending numbers.
- **Fix:** make it safe at once. Wait until everything is still, and measure again with both. If they agree now:
  go on with a top-up. If they still disagree: the robot does not know the amount, so mark the sample. If it
  happens again: hard line 6 or 8.

### 7. The arm stops in the middle of the pour

- **How we notice:** the safety system tells the boss it stopped the arm.
- **Fix:** when the arm may move again, turn the container upright first. Then measure everything, as after any
  failure. All fine: finish as a top-up. Power cut: hard line 10.

### 8. The held container falls

- **How we notice:** the tube-in-fingers check sees no container, the fingers close further, the leak sensor goes
  wet.
- **Fix:** none. Move the arm up and away, and stop everything (hard line 3). The robot never tries to pick up a
  broken glass container.

### 9. The right amount, in the wrong place, without the robot knowing

- **How we notice:** this mistake is silent, so extra checks must find it:
  - **before the pour** (prevention): is this the right target container?
  - **after the pour:** the before/after check looks at the level in **every** nearby container. Only the target
    should have changed.
- **Fix:** none. It cannot be undone. Mark both containers. If it happens again: stop everything.

## All failures in one table

| # | Failure | How we notice | What the boss does |
|---|---|---|---|
| 1 | Too much | Amount watcher | Inside range: carry on. Over range: job sheet (pour off, redo, or mark). Over 90%: do not move |
| 2 | Too little | Amount watcher | Top up, at most 2 times |
| 3 | Small spill | Leak sensor, before/after check, missing liquid check | Tray + harmless + small: carry on. Into another container: mark it. Harmful or big: stop |
| 4 | Turns in the fingers | Tube-in-fingers check, finger opening, slip model | Grip again, finish as a top-up |
| 5 | Edge moves away | Edge-and-opening check, overhead camera | Line up again, finish as a top-up |
| 6 | Does not know the amount | Agree check, "I am alive" | Measure again. Still unknown: mark |
| 7 | Arm stops mid-pour | Safety system | Upright first, measure, then finish |
| 8 | Container falls | Tube-in-fingers check, finger opening, leak sensor | Stop everything |
| 9 | Wrong place, silent | Before/after check on all nearby containers | Mark both containers |

## Still to decide

- **Numbers:** the allowed range for each job, the small-spill limit (2%?), the fill steps (80% and 90%?), and
  how many tries.
- **Pouring off:** for which containers and liquids may the robot pour off extra liquid by itself?
- **The safety stop mid-pour:** can the safety system let the arm turn the container upright before it stops,
  when it is safe to do so? A normal safety stop holds the arm where it is.
- **The spare holder and the waste container:** where they are, and how much they hold.
