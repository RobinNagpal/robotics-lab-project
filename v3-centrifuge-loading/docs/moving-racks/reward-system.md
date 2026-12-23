# The Reward System (in plain words)

The insertion model learns by trial and error: it tries, and it gets **points** (the *reward*). Nobody tells it
how to insert a tube. The points are the only thing that tells it what we want, so choosing them is one of the
most important parts of the training. This page shows when it gets plus points, when it gets minus points, and
why. For how the learning itself works, see [how-the-model-learns.md](how-the-model-learns.md).

## 1. In short

- **One big prize:** + 20 when the tube is let go and rests in its seat.
- **Big penalties for bad endings:** − 10 for a failure, − 5 for running out of time, − 3 for letting go when
  the tube is not seated.
- **Small points on the way**, 50 times a second: a little plus for going down, a little minus for being off
  the hole's centre, pushing, leaning, and using time. They show the model the way to the big prize.

![Where the points come from in one insertion](images/reward-map.png)

## 2. Every plus and minus

One **try** is one insertion. It starts with the tube's tip 1 to 4 cm above the rack, and lasts at most 8
seconds. In that time the model makes a **decision** (a small move) 50 times a second.

### Small points: at every decision

| | What | Points per decision | When it counts | Why we have it |
|---|---|---|---|---|
| ➕ | Going down | + 0.03 for each mm down (going back up takes it away again) | while holding the tube | shows the way: the seat is below |
| ➖ | Off the hole's centre | − 0.01 for each 2 mm off, at most − 0.03 | while holding the tube, until its tip is 5 mm into the hole | line up first, then go in |
| ➖ | Pushing over 1 N | − 0.01 for each N above 1 N | always | be gentle. Under 1 N (the weight of about 100 g) is free, because a light touch is normal |
| ➖ | Leaning | − 0.01 for each 3° | always | a leaning tube gets stuck |
| ➖ | Time | − 0.005 | always | do not wait around |

These look tiny, but they add up. One second is 50 decisions, so one second of being 2 mm off costs 0.5
points, one second of pushing with 3 N costs 1 point, and one second of time costs 0.25.

### Big points: once, when the try ends

| | How the try ends | Points |
|---|---|---|
| ➕ | **Seated:** let go, and 0.5 s later the tube rests in its seat (within 3 mm of the bottom, 2.5 mm of the centre, leaning under 3°) | **+ 20** |
| ➖ | Let go, but 0.5 s later it is not seated | − 3 |
| ➖ | 8 seconds are over and it has not let go | − 5 |
| ➖ | **Failure**, the try stops at once: pushed over 8 N, the tube slipped in the fingers, leaned over 8°, or went far away from the cell | **− 10** |

Why wait 0.5 s before giving the + 20? So the model cannot win by letting go early and looking good for a
moment. The tube must really be resting in its seat after the fingers open.

Why is "not seated" (− 3) milder than a failure (− 10)? The model did nearly everything right and only the last
bit went wrong. A failure can break a tube or spill the sample.

## 3. Watch the points in three tries

These are real tries from the training simulation, seen from the side as if the rack were cut in half. The
numbers on the right are the real points of that try.

**A good insertion.** The rack starts to slide just as the tip enters the hole. The hand follows it, goes down gently,
and lets go at the bottom. All the way down, the total stays under 1 point. Then the + 20 comes: 20.49 in all.

![A good insertion, with its points](images/reward-good.gif)

**Straight down without lining up** (shown 5 times slower). It earns points for going down at first. Then the rack slides, the tube is pushed against
the side of the hole, and the push goes over 8 N. The try stops with − 10: − 10.02 in all.

![Going straight down, with its points](images/reward-fail.gif)

**Hovering.** The hand follows the cell and does nothing wrong, but it never goes down. It loses a little all
the time (being slightly off the centre, and time), and after 8 seconds it gets − 5: − 8.75 in all. So waiting
does not pay.

![Hovering, with its points](images/reward-hover.gif)

These moves come from simple programs, not from the trained model: they show the points clearly.

## 4. How the small points add up in a good try

The same good try as in the first clip, one line for each small rule:

![The small points over a good try](images/reward-good-try.png)

- **Going down** is the only line that goes up: + 2.56 for the whole way down.
- **Time** is the biggest minus: − 1.43 for 5.7 seconds.
- **Off the centre** stops costing once the tip is inside the hole.
- **Pushing** and **leaning** stay near zero, except for a small step at about 3.6 seconds, when the tube touched
  the cell.

All of these together give + 0.49. The ending gives + 20. That is on purpose: the small points only show the way,
and the ending decides.

## 5. What each way of behaving earns

This is how we check the points before training: we play simple behaviours and see what each one earns. **The
behaviour we want must earn the most, by far.**

![Average points of four behaviours](images/reward-behaviours.png)

| Behaviour | How the 64 tries ended | Average points |
|---|---|---|
| Good insertion (the programmed baseline) | 60 seated, 4 failed | **+ 18.5** |
| Straight down, never lining up | 21 seated, 5 not seated, 38 failed | + 0.7 |
| Hover, never go down | 64 ran out of time | − 8.2 |
| Random moves (what a new model does) | 47 ran out of time, 17 failed | − 18.7 |

This order is what we want. A new model starts at the bottom, with random moves. Being calmer is better, going
down is better still, and lining up first is by far the best. So at each stage there is something a bit better
to find next. (With the discount of section 6 the order is the same: + 4.4, − 0.9, − 2.1 and − 6.5.)

## 6. Points that come later count less

The training counts a point that comes later as worth a bit less: each decision later, it is worth 0.995 times
as much. This is called the **discount**. After one second, a point is worth 0.78 of a point now.

![What +20 is worth by when it comes](images/reward-discount.png)

So at the start of a try, a tube seated after 3 seconds counts for 9.4 points, and one seated after 5 seconds for
only 5.7. This makes the model want to finish
quickly, much more strongly than the small "time" minus does.

It also has a danger. If the discount is too strong, the + 20 at the end looks tiny from the start, and the
model does not care about it. That was part of the problem in our first run (section 8).

## 7. How the points change the model

1. The model plays thousands of tries at once, and each decision gets its points.
2. A second network, the **critic**, guesses at each moment: "how many points will still come from here?"
3. If a move led to **more** points than the critic guessed, the model is changed a little so that this move
   becomes more likely. If it led to **fewer**, the move becomes less likely.
4. This repeats for millions of decisions.

The points are used **only in training**. On the robot there are no points and no critic: only the trained
model, which reads the sensors and moves.

## 8. The points can go wrong: our first run

A model does not do what we *want*. It does what *earns points*. In our first Kaggle run (22 Dec) those were
two different things, and the model learned to **let go of the tube at once**, in every try.

| | First run | Now |
|---|---|---|
| Seated | + 10 | **+ 20** |
| Failure | − 5 | **− 10** |
| Going down | + 0.01 per mm | **+ 0.03 per mm** |
| Off the centre, pushing, leaning | 5 to 10 times bigger than now | small |
| A point 1 second later is worth | 0.6 | **0.78** |
| Letting go high above the seat | possible (a failure) | the fingers ignore it |

With the old points, each second of a clumsy try cost so much that ending it at once, even with a failure, was
the cheapest way out. Now going down pays from the first moment, and a failure is the worst ending.

The lesson: **before a long training run, play simple behaviours and check that giving up never pays.** The full
story is in [how-the-model-learns.md, section 6](how-the-model-learns.md), and all the old and new numbers
are in [built.md](built.md).

## 9. Points are not the safety system

A minus only makes something unlikely. It does not make it impossible. So two things are fixed rules in the
program, and the model cannot change them:

- **Over 8 N, the insertion stops.** In training this also gives the − 10.
- **The fingers ignore "let go" until the tube's tip is within 4 mm of its seat.**

## 10. What the points explain about our model

The training is almost done (110 of the 120 million decisions of stage 2, the hard stage). On the same kind of
rack motion:

| | Model so far (training's own checks) | Programmed baseline (the 64 tries above) |
|---|---|---|
| Seated | about 99 % | 94 % (60 of 64) |
| Time per try | about 3.3 s | about 5.8 s |
| Hardest push in a try, on average | about 2.1 N | about 1.7 N |

(Not yet a fair comparison: the tries are different, and 64 is few. The final test gives both the same 4,096
tries.)

The points can explain why the model is fast and a little firmer. Pushing with 2 N costs only 0.01 per decision,
at most 0.5 per second. Finishing in 3.3 seconds instead of 4.3 makes the + 20 count for about 2 points more
(section 6). So being quick pays better than being very gentle. On average the push stays far below the 8 N limit.

If we want a gentler model, we can make the minus for pushing bigger. That needs a new training
run, so first we see how the model does in v3.

## 11. Where it is in the code

- **The points:** `moving-racks/insertion/env.py`: the sizes are at the top (`W_...` for the small ones, `R_...`
  for the endings), and `step`, part 5, gives them.
- **The discount:** `DISCOUNT` in `moving-racks/insertion/train.py`.
- **The fixed rules:** `FORCE_LIMIT` and `RELEASE_GATE` in `moving-racks/insertion/core.py`.
- **The pictures here:** `insertion/reward_tries.py` plays the tries, and `insertion/reward_pictures.py` draws
  them.
