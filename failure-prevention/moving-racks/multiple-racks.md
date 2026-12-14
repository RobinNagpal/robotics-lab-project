# Moving racks, part 2: several racks

This is a plan. Nothing is built yet. It builds on [part 1: one rack](one-rack.md).

## The problem

- The workspace has **two or more racks**. We do not know where they are, or how many slots each has.
- The racks **can look the same**, and so can the tubes.
- Any rack can move at any time: slowly, a few cm every few seconds.
- Example job: a **source rack** holds 4-5 tubes and a **destination rack** is empty. The arm picks a tube,
  works on it with other tools, and places it in the destination. Over the job, the source empties and the
  destination fills.

**The real problem: which rack is which?** Once tubes have moved across, what a rack holds no longer tells you
whether it is the source or the destination.

## At the start: find the racks, then name them

**1. Find every rack.** For each rack, the camera finds its location, its slots, and which slots have tubes.

**2. Name each rack, using the workspace's rules, in this order:**

| Order | Rule | Example |
|---|---|---|
| 1 | **The job's rule about contents** | Source → destination: the rack with tubes is the source, the empty one is the destination. Sample + supply: coloured liquid = sample rack; blue and empty tubes = supply rack. |
| 2 | **The rack's shape**, if the contents cannot decide | The 6-slot rack is one kind, the 8-slot rack the other. |
| 3 | **Ask the operator**, if nothing else decides | "Which one is the source?" |

Asking is fine here, at the start, before the job runs. If the job says how many racks there should be and the
camera finds a different number, ask. Ask too if a rack fits no rule.

## The main idea: name once, then keep the names

After naming, the robot **never names the racks from scratch again**. It keeps:

- **the names:** rack 1 = source, rack 2 = destination;
- **a contents map, updated after every pick and every place:** "source: tubes in slots 4, 5; destination: tubes
  in slots 1, 2, 3".

So a full destination and an empty source are not confusing. The robot does not guess from what it sees; it
remembers what it did.

## Two ways to keep the names when racks move

The camera does not know names. It only sees "racks at these spots". The software passes the names on from one
look to the next.

### Approach A: look again before each pick and each place

- Between two looks, a rack may have moved several cm, so the robot must work out again which rack is which.
- **Clues, strongest first:**
  1. **Rack shape:** a different number of slots or a different size.
  2. **Tube pattern compared with the map:** "the destination should have tubes in slots 1-3; this rack does".
  3. **Closeness:** which rack is nearest to where each one was last time.
- If the clues agree, carry on. If they disagree or cannot decide, **stop**. Never guess.
- **Weak point:** if someone **swaps** two identical racks with the same tube pattern between looks, nothing can
  tell them apart. This is a loophole (see below).

### Approach B: watch all the time

- The camera looks every 0.1 s. Each rack in the new picture gets the name of **the closest rack in the last
  picture**.
- A rack moves only about 2 mm in 0.1 s, while racks stand tens of cm apart, so the closest one is always right.
  It works even when several racks move at once.
- **It even handles a swap:** if someone carries rack A to rack B's spot and B to A's spot, the camera sees each
  rack travel, picture by picture, and the names travel with them.
- **Weak point:** if a rack is **hidden** while it moves (behind a person or the arm) or leaves the view, its name
  is lost. When it reappears, the robot uses Approach A's clues. If they cannot decide, this is a loophole (see
  below).
- On every look, the tube pattern is also compared with the map as a **double-check**.

| | A. Look before each pick / place | B. Watch all the time |
|---|---|---|
| One rack moves a little | ✅ (closeness, pattern) | ✅ |
| Several racks move at once | Usually ✅ (clues) | ✅ |
| Two identical racks swapped | Only if the tube patterns differ; else a loophole | ✅ (saw them travel) |
| A rack hidden while it moves | Clues, else a loophole | Clues, else a loophole |
| Vision speed needed | Slow is fine | Fast (about 10 pictures a second) |

**Suggestion: Approach B.** With several racks, keeping the names is the real problem, and watching all the time
keeps them without guessing.

## The cases

The one-rack cases still apply to each rack: moving while picking, while placing, a rack taken away. The new
ones are:

| # | What happens | What the robot does |
|---|---|---|
| 1 | A rack moves while the arm works at another rack | Only the map changes. The arm is not interrupted. |
| 2 | The rack the arm is using moves | Same as one rack: follow (B), or go up and retry (A). |
| 3 | Several racks move at once | B: tracking keeps every name. A: clues, else stop. |
| 4 | Two racks are swapped | B: names follow the racks. A: tube pattern, else stop (loophole). |
| 5 | Racks are pushed together until they touch | Vision must tell racks apart by their own outline and slot grid. If unsure, stop (loophole). |
| 6 | A rack is hidden by a person or the arm while it moves | When it reappears: clues. If they cannot decide, this is a loophole (below). |
| 7 | A rack leaves the camera view | The robot no longer knows where it is. See loophole 1 below. |
| 8 | A rack leaves and comes back | The camera sees it as a new rack. See loophole 2 below. |
| 9 | An extra rack appears, or one is missing at the start | Do not guess. Stop before starting. |
| 10 | The arm holds a tube and the destination moves | Same as one rack: follow (B), or go up and retry (A). If the tube is already going in, see [placing while the rack moves](placing-while-moving.md). |
| 11 | The destination is full, or the source is empty | The job is done. |

## Loopholes: what these approaches cannot solve

Some cases cannot be solved with cameras and tracking alone. "Ask the operator" is not a real answer here: in
the middle of a job, nobody is standing by to answer. In these cases the robot can only **stop safely** and
report that the job cannot go on.

**1. A rack leaves the camera view.**
- Even with Approach B, the tracker can only say "this rack is gone". It has no idea where the rack is now.
- If the arm needs that rack (to pick from it, or to place the tube it is holding), it **must stop**: it holds
  the tube up high, or puts it in a spare holder.
- If the arm is working with another rack, it can finish that part, but the job stops when it needs the
  missing rack.

**2. A rack leaves and comes back.**
- The camera sees it as a **new rack**. The tracker has no link between "the rack that left" and "the rack that
  arrived".
- **Only differences can link them:**
  - a different number of slots or a different size from the other racks;
  - a tube pattern that matches only the missing rack in the map;
  - simple elimination: exactly one rack went missing and exactly one new rack appeared.
- **If the racks are identical and the tube patterns do not tell,** the robot cannot know which rack it is. If
  it guesses, it may put tubes in the wrong rack. So it must stop.
- **Even when it knows which rack it is,** it cannot know:
  - which way round the rack is, if the rack is even and its tube pattern fits both ways;
  - whether someone swapped tubes between slots while the rack was away, if the tubes look the same.

**3. Two identical racks are hidden at the same time and swapped.**
- For example, a person stands in front of both and swaps them. When they reappear, the tracker gives the names
  back by closeness, and **gets them the wrong way round**.
- If the tube patterns are the same, nothing catches it. This is the **worst loophole**, because the robot does
  not even know it is wrong.

**4. Racks pushed together and moved as one.**
- If vision cannot separate them, it may not know which part belongs to which rack after the move.

**5. A rack carried fast across the others.**
- If a person carries a rack quickly past another identical rack, their paths cross between two pictures, and the
  tracker can swap the names.
- This is rare with slow moves, but possible when racks are picked up by hand.

**What would close these loopholes** (all outside the camera + tracking approaches):
- **A visible difference on each rack:** a colour, a shape, or a label.
- **Cameras that cover the whole area** where racks can go, so a rack never leaves the view.
- **Fixed areas for racks** (for example marked zones on the bench), so a returning rack is identified by where
  it is put back.

## How to build it

- [Vision model + programmed movement](multiple-racks/vision-and-program.md): vision finds the racks, a
  *tracker* keeps their names, and a program works out the arm's movement.
- [Learning for everything](multiple-racks/all-learning.md): a trained model moves the arm. It still needs help
  to know which rack is which.

## Still to decide

- The naming rules for each workspace we want to support.
- How long a rack can be hidden before its name counts as lost.
