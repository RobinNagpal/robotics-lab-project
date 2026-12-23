# Insertion Model: How We Test It, and the Results

This page answers three questions in simple words:

1. How do we know if a try was right, when nobody gave the model the right moves?
2. What is the "programmed baseline", and why compare with it?
3. If we can write rules, why do we need a model?

## 1. The result

Our model and the baseline did the same insertions in the simulation, with the rack moving. (An *insertion* is
putting one tube into its cell in the rack.)

| | Our model | Programmed baseline |
|---|---|---|
| Tubes put in correctly | **99.1 %** | 96.5 % |
| Failed | **26** of 2,962 | 105 of 2,962 |
| Time for one insertion (the middle try) | **3.2 seconds** | 5.6 seconds |
| Hardest push on the tube (the middle try) | 2.1 N | **1.3 N** |

**The model fails about 4 times less often, and it is faster. But it pushes the tube harder.** (N is explained in
section 6.)

This is in the simple training simulation. The test in v3, with the full robot arm, is not done yet.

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

**The baseline is not the correct answer.** It is only another player, and it can fail too: it failed 105 times.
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

For the results we put the tries into groups, by where the tube was when the rack started to move. The numbers on
this page are from the 4 groups below, 2,962 tries. The other 1,134 tries (the rack never moves, or it is
already moving at the start) are in the results file and will be added here.

## 5. If we can write rules, why do we need a model?

It is a fair question. The rules alone already get 96.5 %. If that had been good enough, or if the model had not
been better, we would use the rules: they are simpler. That is why we test the baseline at all. **It tells us
whether the model is worth having.**

![Failed tries out of 100, by group](images/results-failures.png)

- **Above the rack**, both are equally good. This part is easy: follow the rack. Rules are enough.
- **At the hole, inside the cell and at the bottom**, the rules fail much more often. The worst case is the rack
  moving when the tube is at the bottom: the rules fail 7 times in 100, the model 1 or 2 times.

Why is it hard to write rules for this? Many things happen at the same moment: the rack slides, the tube touches
the wall, the camera's information is a little late, the arm reacts a little late. For each mix of these,
someone has to think of a rule and choose its numbers. The model finds out by itself what works, by trying
hundreds of thousands of times.

Two honest points:

- Someone could spend more time on the rules and make them better. We did not test how far that goes.
- We have not yet looked at each failed try to see exactly why the rules, or the model, failed.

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

## 7. What is not tested yet

- **v3 with the full robot arm.** This is the next test. There the baseline put in 16 of 16 tubes. The model will do
  the same runs.
- **A real camera tracker.** Now the rack's place comes from the simulation, with errors added on purpose.
- **A real robot.**
