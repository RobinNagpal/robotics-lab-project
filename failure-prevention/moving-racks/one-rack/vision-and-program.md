# One rack: vision model + programmed movement

Part of [Moving racks, part 1: one rack](../one-rack.md).

A **vision model** finds the rack, its slots and its tubes. A **program** works out how the arm moves there.

## Vision: what it must find

| When | What | How fast |
|---|---|---|
| First look (start, or the rack comes back) | The rack's location, its slots, which slots have tubes | A few seconds is fine |
| Approach A: before each pick and place | The rack's location, and whether the slot is empty | About 1 second is fine |
| Approach B: all the time | Only the rack's location | Fast: about 10 pictures a second |

**How a picture becomes a location:** a depth camera gives the distance to every pixel. We know where the camera
is mounted, so each pixel on the rack becomes a point in cm. Those points give the rack's location.

## Vision models

| Model | What it does | Training? | Speed | Fits |
|---|---|---|---|---|
| **YOLO** | Finds objects it was trained on. Its turned-box version gives the rack's turn; its keypoint version finds the corners or slot centres | Yes (pictures from the simulation) | Fast | First look, A and B |
| **SAM 3** | You give a word ("rack", "hole", "tube") and it draws the exact outline. With depth it gives an exact location | No | Slow | First look, A |
| **Gemini Robotics-ER** | You ask in words ("how many slots, which are empty?") and it answers with points on the picture | No | Slow (seconds), paid, needs internet | First look, second opinion |
| **Grounding DINO / OWLv2** | Finds objects by name, as boxes | No | Medium | First look; auto-labelling pictures to train YOLO |
| **FoundationPose** | Gives the rack's exact location in every frame, from a 3D model of the rack | No | Fast, but needs an NVIDIA graphics card | B |
| **Shape fitting (ICP)** | Not learned: slides the rack's shape until it lines up with the depth points | No | Fast | Polishing a rough location |

**Suggestion:**
- **First look:** SAM 3 + depth. It needs no training and is exact, and it can count the slots.
- **Approach A:** SAM 3 again (or YOLO).
- **Approach B:** YOLO trained on simulation pictures, polished by shape fitting.

## Movement

- **Store a target as "slot 3 of the rack", never as a table position.** For example: above slot 3, then down
  into it.
- **Each time the arm moves,** the program turns the target into joint angles (this is *inverse kinematics*) and
  a path that hits nothing (a *path planner*), using the rack's **current** location.
- **With Approach A:** plan once, after each look. If the rack moved during the move, go up, look and plan again.
- **With Approach B:** keep moving the target with the slot (*following*), aiming a little ahead because the
  rack keeps moving. Factories use this to pick parts off moving belts.
- **Lining up over the slot:** the arm blocks the overhead camera here, so a wrist camera (if we fit one) measures
  the gap between the tube's tip and the hole.
- **Last few millimetres:** done by feel. The wrist's force sensor feels the tube touch the bottom, and the arm
  gives way sideways if the rack pushes.

## Good and bad

- **Good:** the standard way, and predictable. Each part can be tested on its own, so when it fails you can see
  why.
- **Bad:** several parts to connect: vision, map, planner.
