# Placing a tube while the rack moves

This is a plan. Nothing is built yet. It applies to [one rack](one-rack.md) and to
[several racks](multiple-racks.md).

## 1. The problem

The arm is lowering a tube into a slot. The tube is a few cm above the rack, or its tip is already inside the
hole, and **the rack starts to move**.

This is the hardest moment of the whole job:

- the hole leaves only about 1 mm of room around the tube;
- the camera's view is partly blocked by the gripper;
- the tube may already be touching the rack.

## 2. What a good reaction looks like, by depth

The right reaction depends on **how deep the tube is** when the rack starts moving. The robot will learn this
behaviour itself (section 6), but this is what we want it to end up doing:

| Phase | Where the tube is | Good reaction when the rack moves |
|---|---|---|
| **1. Above** | More than about 2 cm above the rack | Stop going down, move sideways with the rack and stay over the slot. Go down again once lined up. |
| **2. Entering** | The tip is just above the hole or just inside the rim | The riskiest moment: the tip can catch the rim or a neighbouring tube. Go up a little (1-2 cm), follow the rack, and go down again once lined up. |
| **3. Inside** | The tube is partly in the hole | The tube and the rack are now locked together, and the hole wall will push the tube. Either **ride along** (be soft sideways, move with the push, keep pressing gently down), or, if the tube is already deep, **let go** so the rack carries it and it drops the last bit. Pulling straight out while the rack moves can jam or tilt the tube. |
| **4. At the bottom** | The tube is seated | Open the gripper, then rise while moving sideways with the rack, so the open fingers miss the tubes next to it. |

## 3. Touching cannot be avoided, so plan for it

- The camera sees a move a little late, about 0.1 s.
- At 2 cm a second, the rack has gone about 2 mm before the arm can react. That is more than the 1 mm of room in
  the hole.
- So when the rack moves with the tube inside, **the tube will touch the hole wall**. Vision alone cannot stop
  this.
- What matters is how the arm behaves **when** it is touched: it must be **soft sideways**, like a spring, not
  stiff. This is called *compliance*.
- This is why the force sensor is so important.

## 4. The force sensor

### How it works

- The sensor sits in the arm's **wrist**, between the arm and the gripper. Many arms have one built in.
- It gives **6 numbers**, many times a second:
  - **Push** in 3 directions: left/right, forward/back, up/down. These are measured in newtons (N).
  - **Twist** around those 3 directions: how hard something tries to turn the wrist. This is called *torque*.
- **It feels direction**, not only pushes from below.

**Example:** the tube is going down and the rack moves to the right. The left wall of the hole hits the tube and
pushes it to the right. The sensor reads "push to the right", so the arm should move right, with the push. When
the push is back to about zero, the arm is riding along with the rack.

**The twist tells where the touch is.** The tube's tip is far below the wrist, so a sideways push at the tip twists
the wrist more than the same push near the fingers. From the push and the twist together, the robot can tell
whether it touched at the tip (rim, wall or bottom) or higher up.

### Three practical things

- **Zero it first.** The tube and gripper have weight. Before going down, the sensor is set to zero while holding
  the tube, so it shows only new pushes.
- **It is noisy.** Readings jitter, and fast arm moves show up as small fake pushes. The model must learn to
  ignore these.
- **The tube can slip or turn in the fingers,** and then part of a push never reaches the sensor. A firm grip
  helps.

### What the force tells the robot

| What it feels | What it means |
|---|---|
| A push **up**, before the tube is in | The tip hit the rim, not the hole |
| A push **sideways** | The rack is moving and a wall is pushing the tube. The sensor often notices before the camera does. |
| A push **up**, at the right depth | The tube has reached the bottom |
| A **very strong** push in any direction | Something is wrong |

## 5. How the robot knows how deep the tube is

Depth is the second key number, next to force. It comes from three things the robot already knows:

1. **Where the hand is.** The arm always knows its hand's exact position from its joint angles.
2. **How far the tube sticks out below the fingers.** This is measured once, when the tube is picked up.
3. **Where the top of the rack is.** Vision gives this.

```
tip height = hand height − tube length below the fingers
depth      = rack top height − tip height     (above the rack: depth is negative)
```

**At the bottom:** the depth matches the hole's depth, *and* the sensor feels a push up. Both together mean the
tube is seated.

## 6. Three learned models

| Model | Job | How it learns |
|---|---|---|
| **1. Vision** | Find the rack and the slot, keep the racks' names, measure the rack's speed | Trained on simulation pictures, with a tracker on top |
| **2. Reach** | Bring the tube to above the slot, and follow the slot while the rack moves | Copies examples (imitation learning, e.g. ACT or Diffusion Policy) |
| **3. Insertion** | The last few cm: go in, follow, back off, ride along, let go | Trial and error in the simulation (reinforcement learning) |

### Model 1: Vision

- **Gets:** camera pictures, about 10 a second.
- **Gives:**
  - where the target slot is;
  - where the top of the rack is;
  - how fast the rack is moving, and in which direction;
  - which rack is which (when there are several).
- **Learns from:** simulation pictures, where the right answers are known.
- See [one rack: vision](one-rack/vision-and-program.md) and [several racks: tracker](multiple-racks/vision-and-program.md).

### Model 2: Reach

- **Gets:** the slot's location and speed from vision, and the arm's joint angles.
- **Gives:** arm movements towards a point about 3 cm above the slot, staying over it while the rack moves.
- **Learns from:** recorded examples. In the simulation, a teacher (which can see the true slot location) does the
  reach many times with the rack moving, and the model copies it.
- **It is the easy part:** nothing touches anything yet.

### Model 3: Insertion

This is the key model. It makes all the decisions in the last few cm by itself.

**It gets, about 50 times a second:**

| Value | How many numbers | Where it comes from |
|---|---|---|
| Push (left/right, forward/back, up/down) | 3 | Force sensor |
| Twist | 3 | Force sensor |
| Depth of the tube in the hole | 1 | Hand height + tube length + rack top (section 5) |
| Where the slot is, compared with the tube's tip (left/right, forward/back) | 2 | Vision |
| Rack speed (left/right, forward/back) | 2 | Vision |
| Hand speed | 3 | The arm |
| Gripper: open or closed | 1 | The gripper |
| *Optional:* a small wrist-camera picture | 1 picture | Wrist camera |

The force sensor reads very fast, but vision gives a new answer only 10 times a second. Between pictures, the
model uses vision's latest answer.

**It gives:**

- a small hand move: sideways, down or up, and a little tilt;
- **how soft to be** sideways, from stiff (in the air) to soft (inside the hole). This is called *variable
  impedance*;
- open or close the gripper.

**The decisions it has to learn** (nobody writes these as rules):

- keep going down;
- pause;
- go up a little and try again;
- follow the slot sideways;
- ride along with a push;
- let go;
- rise while following.

### Model 3's reward: what we tell it is good and bad

In trial and error, the model tries things and gets **points**. Over thousands of tries it learns to do what earns
points. We only decide the points:

| Good (points added) | Bad (points taken away) |
|---|---|
| Tube seated, upright, in the right slot (the big reward) | Tube dropped, or outside the slot |
| Getting deeper when it is safe | Strong pushes (the stronger, the more points lost) |
| Finishing quickly | Tube tilted |
| | Fingers hitting a neighbouring tube |
| | Pushing over the force limit: the try ends at once, with a big loss |

We never say "go up when the rack moves at the rim". The model finds that out, because that is what earns the
most points.

### Why trial and error here, and not copying examples

Reach copies examples, but insertion learns by trial and error. This is on purpose.

**Copying examples** (imitation learning, e.g. ACT or Diffusion Policy) needs someone to show the right move at
every moment. The model copies those moves, so the examples must already hold the answer, for example: "the tip
is 3 mm into the hole and the rack moves right at 2 cm a second, so move right at 2 cm a second, keep going down
at 5 mm a second, and be this soft".

- **For reach, such examples are easy.** A simple teacher in the simulation sees the true slot and moves above
  it. Nothing touches anything, so there is one obvious right move.
- **For insertion, nobody can give them:**
  - **A person cannot.** Steering the arm by hand to 1 mm, while feeling the push and reacting within a tenth of
    a second, is beyond human reflexes. The examples would be slow and full of small mistakes, and the model
    would copy the mistakes.
  - **A written teacher cannot either,** unless we write exactly the rules we want to avoid: a speed and a
    softness for every depth, rack speed and push. And we do not know those numbers.
- **Copying only covers what was shown.** If the rack jerks at a moment no example covered, for example just as
  the tip catches the rim, a copying model does not know what to do. Its own small errors also lead it into such
  moments.

**Trial and error** (reinforcement learning) needs only the points table above. We say *what* a good result is
(seated, upright, gentle), not *how* to get there.

- The model tries thousands of moves in the simulation, with the rack moving at every depth, and keeps what earns
  points. It finds the speeds, directions and softness by itself.
- It meets the awkward moments, including its own mistakes, and learns to get out of them.
- Touch depends on friction and small forces. The model learns from what really happens when things touch, not
  from what someone guessed.

**Copying is still used, at the end.** In the teacher → student step below, the student copies the teacher. That
works because the teacher is now a good example-giver: it was found by trial and error. Trial and error finds the
right moves; copying moves them onto what a real robot can sense.

**The cost:**

- the simulation's touch and friction must be believable;
- it needs many tries (cheap here, as each is only 1-2 seconds);
- the points table must be right. If it is wrong, the model finds a shortcut: for example, it never goes down, so
  it never loses points for strong pushes. This is why getting deeper earns points.

### How model 3 learns without huge data: teacher → student

1. **Teacher.**
   - In the simulation, a first model learns by trial and error while seeing the **true** rack location and
     speed.
   - It is fast, because no pictures are drawn.
   - Each try is only 1-2 seconds, with the rack moving at random at every depth, so the simulation can run
     thousands of tries.
2. **Student.**
   - A second model learns to copy the teacher, using only what a real robot has: force, depth, vision's
     estimate and the wrist camera.
   - The student is the one that runs on the robot.
3. **Variety.**
   - During training, friction, rack speed, sensor noise and camera delay change at random.
   - This way the student does not depend on a perfect simulation. This is called *domain randomization*.

## 7. How the three models work together

```
          Vision (always on, ~10 a second)
     slot location · rack top · rack speed · names
             │                         │
             ▼                         ▼
   ┌──────────────────┐   hand over   ┌───────────────────────┐
   │      Reach       │ ────────────▶ │       Insertion       │ ◀── force sensor (6 numbers)
   │ get above the    │               │ go in, follow, back   │ ◀── depth
   │ slot, follow it  │ ◀──────────── │ off, ride along,      │
   └──────────────────┘   hand back   │ let go                │
                                      └───────────────────────┘
```

- **Vision runs all the time** and feeds both other models.
- **Reach is in charge first.** It brings the tube over the slot and follows it.
- **Hand-over:** when the tip is about 3 cm above the rack and lined up within a couple of mm, insertion takes
  over.
- **Hand-back:** if insertion backs out above 3 cm (for example, the rack keeps moving a lot), reach takes over
  again and follows from above until things settle.
- **When the camera is blocked** by the gripper, insertion leans more on the force sensor and the wrist camera.
- **After letting go:** insertion rises clear of the tubes, then hands back to reach for the next job.

### One placing, step by step

The rack moves while the tube is 1 cm into the hole:

| Moment | Vision says | Force sensor says | Who is in charge | What it does |
|---|---|---|---|---|
| 1 | Slot here, rack still | Nothing | Reach | Moves the tube above the slot |
| 2 | Lined up, tip 3 cm above | Nothing | Hand-over → Insertion | Starts going down, stiff |
| 3 | Tip entering | Nothing | Insertion | Goes soft sideways, keeps going down |
| 4 | Depth 1 cm; rack starts moving right | Push to the right | Insertion | Rides along to the right, keeps gently pressing down |
| 5 | Rack stops | Push back to about zero | Insertion | Goes on down |
| 6 | Depth = hole depth | Push up | Insertion | Seated: opens the gripper |
| 7 | Rack still | Nothing | Insertion → Reach | Rises clear, hands back |

## 8. One thing that is not learned

A **hard force limit**: if the push goes over a set value, the arm stops.

It is one number, not a set of rules. Safety should not depend on a model behaving well, so this stays fixed even
though everything else is learned.

## 9. Why three models, and not one or two

| Option | What it is | Data needed |
|---|---|---|
| **3 models** (this plan) | Vision + reach (imitation) + insertion (trial and error, teacher → student) | Smallest: pictures, a few hundred reach examples, short insertion tries |
| **2 models** | Vision + one motion model that does reach and insertion, with force added as an input | Medium: the examples must show the rack moving at every depth |
| **1 model** | Pictures + force → moves, for the whole job (e.g. ACT or Diffusion Policy) | Largest |

With 3 models, each one is small, needs little data, and can be tested on its own. If placing fails, you can see
whether vision, reach or insertion was at fault.

## 10. When placing still goes wrong: recovery, not covered here

Everything in this plan is about **preventing** failure: stay over the slot, be soft, back off in time. Touching
the hole wall is not a failure in itself: section 3 expects it, and the insertion model is trained to ride along.
Short retries (go up a little, try again) are also part of prevention.

Even so, some placings will fail, for example:

- the rack jerks faster than the arm can follow, and the tube jams tilted in the hole;
- the tube or the fingers knock a neighbouring tube;
- the tube slips in the fingers, or is dropped;
- the force limit (section 8) stops the arm with the tube half in.

These belong to **failure recovery**, a separate topic. Recovery has to:

1. **notice** the failure, from force, depth and the camera;
2. **make it safe**: stop pushing, hold still;
3. **fix it** (pull the tube out and try again, pick up a dropped tube, straighten a knocked neighbour) or, if it
   cannot, stop and report it as a loophole.

The force limit is where prevention ends and recovery begins. What prevention adds is that failures stay rare and
gentle: with low pushes, a failed placing leaves the tubes where they can be picked up again.

## 11. Still to decide

- **The holes:** do they have a sloped "funnel" edge at the top? How deep are they?
- **How the rack moves:** smoothly, or in sudden jerks? Jerks make phase 3 much harder.
- **The force sensor on our arm:** its exact type, and how many readings a second it gives.
- **The simulation's touch and friction** are never exactly real, so the insertion model needs checking on a real
  robot.
