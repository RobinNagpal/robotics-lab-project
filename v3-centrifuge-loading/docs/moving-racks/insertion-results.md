# Insertion Model: How We Test It, and the Results

This page answers three questions in simple words:

1. How do we know if a try was right, when nobody gave the model the right moves?
2. What is the "programmed baseline", and why compare with it?
3. If we can write rules, why do we need a model?

## 1. The result

Our model and the baseline did the same 4,096 insertions in the simulation. In most of them the rack moves. (An
*insertion* is putting one tube into its cell in the rack.)

| | Our model | Programmed baseline |
|---|---|---|
| Tubes put in correctly | **99.3 %** | 97.3 % |
| Failed | **28** of 4,096 | 109 of 4,096 |
| Time for one insertion (the middle try) | **3.2 seconds** | 5.6 seconds |
| Hardest push on the tube (the middle try) | 2.1 N | **1.3 N** |

**The model fails about 4 times less often, and it is faster. But it pushes the tube harder.** (N is explained in
section 6.)

This is in the simple training simulation. **In v3, with the full robot arm, it is the other way round: the model
did worse than the baseline** (section 7). So for now, v3 keeps using the baseline.

## 2. How do we know if a try was right?

It depends on what the model gives us.

| Kind of model | What it learns from | How we check it |
|---|---|---|
| **YOLO** (finds things in a picture) | pictures with the true outline | compare its outline with the true outline: how far off is it? |
| **Imitation** (ACT) | examples of the right moves | let it do the task on new cases: did the task succeed? |
| **Reinforcement learning** (this model) | points for good and bad results | let it do the task on new cases: did the task succeed? |

So for this model there are **no true moves**. Nobody can say "at this moment, the right move was 2 mm to the
left". Many different ways of moving can all put the tube in correctly.

But we do have a **true result**. The simulation knows exactly where the tube and the cell are. So after the
fingers let go, we wait half a second and check three things:

| Check | The tube is right if |
|---|---|
| Is it at the bottom? | it is within 3 mm of where a resting tube sits |
| Is it in the centre of the cell? | it is within 2.5 mm of the centre |
| Is it upright? | it leans less than 3° |

All three are yes: **seated**, the try is right. Anything else is a **fail**. A try also fails if something went
wrong on the way: the push was too hard, the tube slipped in the fingers or leaned too much, or 8 seconds ran
out.

It is like a driving test. The examiner does not compare your hands with a list of correct hand movements. The
examiner checks whether you parked inside the lines without hitting anything.

## 3. What is the programmed baseline?

It is a small program we wrote, with fixed rules. There is no learning in it:

1. Move sideways with the rack, and close the gap to the cell's centre.
2. Go down only when the tube is less than 1 mm from the centre. Otherwise wait above the hole.
3. Inside the cell, go down slowly. Stop going down while the push from below is over 1.5 N.
4. At the bottom, let go.

It reads the same sensors as the model and controls the same hand.

**The baseline is not the correct answer.** It is only another player, and it can fail too: it failed 109 times.
The model never copies it and never sees it.

There are three different sets of rules here, and they are easy to mix up:

| Rules | What they are for | Who uses them |
|---|---|---|
| The baseline's rules | say **how to move** | only the baseline |
| The points (plus and minus) | say **what is good and bad** | only the model, only while training |
| The check in section 2 | says **right or wrong** | used for both, in the test |

## 4. How we compare the two

![The same tries and the same check for both](images/results-same-test.png)

Both get **the same tries**. In try number 1, the rack moves in exactly the same way for both, the tube starts in
the same place, and the sensors have the same errors. The same check then says seated or failed. So a
difference in the score comes from the player, not from luck.

**How many cases?** 4,096 tries for each. We did not write them by hand: the computer picks each one at random.
The tries were picked again for the test, so they are not the ones the model trained on. What changes from
try to try:

- when the rack starts to move, which way, how fast (up to 3 cm per second), smooth or sudden;
- where the tube starts;
- how wrong and how late the sensors are;
- how heavy the tube is, and how much it rubs against the rack.

For the results we put the tries into 6 groups, by where the tube was when the rack started to move (section 5).
In one group the rack never moves.

## 5. If we can write rules, why do we need a model?

It is a fair question. The rules alone already get 97.3 %. If that had been good enough, or if the model had not
been better, we would use the rules: they are simpler. That is why we test the baseline at all. **It tells us
whether the model is worth having.**

![Failed tries out of 100, by group](images/results-failures.png)

- **When the rack stands still, or starts to move while the tube is still above it**, both are about equally good.
  This part is easy: follow the rack. Rules are enough.
- **When it starts to move with the tube at the hole, inside the cell or at the bottom**, the rules fail much more often. The worst case is the rack
  moving when the tube is at the bottom: the rules fail 7 times in 100, the model 1 or 2 times.

Why is it hard to write rules for this? Many things happen at the same moment: the rack slides, the tube touches
the wall, the camera's information is a little late, the arm reacts a little late. For each mix of these,
someone has to think of a rule and choose its numbers. The model finds out by itself what works, by trying
hundreds of thousands of times.

How the failed tries failed:

| | Our model | Programmed baseline |
|---|---|---|
| The tube slipped in the fingers (pushed too hard from below) | **1** | 49 |
| The tube leaned too much | **10** | 33 |
| Let go, but the tube was not right in its place | 17 | 17 |
| 8 seconds ran out | **0** | 10 |
| All failed tries | **28** | 109 |

So the model learned to avoid pushing the tube until it slips. What is left for it is mostly the last moment:
letting go when the tube is not quite in place.

Two honest points:

- Someone could spend more time on the rules and make them better. We did not test how far that goes.
- We know how each try failed, but we have not yet looked at them one by one to see why.

## 6. What does "push" and "N" mean?

**N (newton) is a unit of force.** It says how hard something pushes. 1 N is about how hard a 100 g weight, such
as a small apple, presses on your hand.

When the tube goes into the cell, it can touch the rack: the edge of the hole, the side wall, or the bottom. Then
the tube presses on the rack, and **the rack presses back on the tube just as hard**. If the rack slides while
the tube is inside, its wall pushes the tube sideways. A sensor in the robot's wrist feels this push.

| Push | What it means |
|---|---|
| under 1 N | a light touch. This is normal, so it costs no points |
| 1.3 N | the baseline's hardest push in the middle try |
| 2.1 N | the model's hardest push in the middle try, like a 200 g weight |
| over 8 N | too hard: the robot stops, and the try is a fail |

The model probably pushes harder because it moves faster. This is still far below 8 N, but we should watch it in v3.

## 7. The test in v3, with the full robot arm

Both did the same runs (23 Dec):

| | Our model | Programmed baseline |
|---|---|---|
| Step 1 with a moving rack, tubes put in correctly | 13 of 16 | **16 of 16** |
| The whole job, everything right | 0 of 3 | **2 of 3** |

In the whole job, two of the model's three bad runs came from a bad insertion. In the third, all tubes were loaded
and balanced, but one ball of water was spilled. The baseline spills in that same run too.

We followed the 3 bad insertions of Step 1 moment by moment:

- **Two times, it let go too early.** The tube was 3 to 4 mm above its seat and 2 to 3 mm off the centre. Its tip
  landed on the small wall around the seat, and the moving rack tipped it over.
- **One time, the tube got caught on the edge of the hole.** The rack moved just as the tube went in, and the hand was
  2 to 3 mm behind. The model kept pushing, until the 8 N safety stop.

Why did training not show this? Because the tube in training was too simple. See "Why the model did worse in v3"
below.

### A larger test in v3

16 tubes is a small test, so we did a larger one (`moving-racks/v3/put_backs.py`). It takes 9 moments from v3 where a
tube is about to go into the rack, and tries each with 4 different rack motions: 36 tries, the same for each
player. A third player is our model with a **stricter rule**: it may let go only within 2.5 mm of the seat, not 4 mm.

| | Baseline | Our model | Our model, stricter rule |
|---|---|---|---|
| Tubes put in correctly | **36 of 36** | 29 of 36 | 30 of 36 |
| Let go, but the tube was not right in its place | **0** | 5 | **0** |
| Stopped by the 8 N safety limit, still holding the tube | **0** | 2 | 6 |
| Hardest push (the middle try) | **1.4 N** | 1.8 N | 1.9 N |
| Time (the middle try) | 4.8 s | **2.7 s** | **2.7 s** |

What this tells us:

- **The baseline is clearly better in v3.** There was no try where the model succeeded and the baseline failed.
- **The stricter rule does not solve the problem.** It makes the failures safer: the robot stops and still holds the
  tube. But it fails almost as often, because the model pushes the badly placed tube down until the safety stop.
- **It is not only about the moving rack.** Two of the model's 7 failures happened while the rack stood still.

So a rule on top is not enough. The training must look more like v3.

### Why the model did worse in v3

To make training fast, we did not use the whole v3 scene. We kept only a simple hand, one tube and one rack cell. That
was fine. **The mistake was that we made the tube too simple as well.** We checked this on 24 Dec. Two things about
the tube were different:

| | In training | In v3 |
|---|---|---|
| **The tube's shape** (the bigger cause) | perfectly smooth | built from small boxes, with a tiny step near the bottom. The step can catch on the edge of the hole |
| **How the tube hangs** | straight | a little crooked, about 0.5 to 2° |

So the model never met these two things while it was learning. With the easy tube, it learned habits that are not
safe in v3: it goes down at full speed, moves a little to the side near the bottom, and lets go as early as it can.

The baseline does not know about the step or the crooked tube either. But its rules are careful: it lines up first,
goes down slowly, and keeps moving back to the centre. So these two things do not hurt it much.

**How we know this is the cause:** we put v3's tube into the training scene, and the model got worse there too.

| Tubes put in correctly | Our model | Baseline |
|---|---|---|
| Training scene, as it was | **99.5 %** | 97.8 % |
| With v3's tube shape, and a grip that can slip as in v3 | 84.5 % | **99.0 %** |
| The same, and the tube also hangs crooked | 72.8 % | **99.2 %** |

(The first row is 4,096 tries for each, the other two are 400. This is a quick copy of the training scene on the Mac,
so the first row is slightly different from section 1.)

**What is next:** train the model again with v3's tube shape, a crooked tube and a grip that can slip. We expect it to
get close to the baseline, or to beat it again. But we will only know after the new training and a new test in v3.

## 8. What is not tested yet

- **A real camera tracker.** Now the rack's place comes from the simulation, with errors added on purpose.
- **A real robot.**
