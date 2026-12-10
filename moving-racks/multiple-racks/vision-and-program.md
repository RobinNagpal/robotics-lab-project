# Several racks: vision model + programmed movement

Part of [Moving racks, part 2: several racks](../multiple-racks.md).

There are three parts:

1. **Vision** finds every rack.
2. A **tracker** keeps each rack's name from one picture to the next.
3. A **program** moves the arm, the same way as for one rack.

## 1. Vision: find every rack separately

The vision models are the same as for one rack (see
[one rack: vision models](../one-rack/vision-and-program.md#vision-models)). One thing is new: the model must
find **each rack on its own**, even when two racks touch.

- **Models that outline each object separately** do this well:
  - SAM 3, with the word "rack";
  - YOLO's segmentation or turned-box versions, trained on simulation pictures.
- **To check that a big outline is really one rack,** count its slots and compare with its size. Two racks
  pushed together look like one rack with too many slots in an odd shape.

## 2. Tracker: keep the names (only for Approach B)

Every 0.1 s the camera gives a new picture with some racks in it, but no names. The tracker decides which rack
in the new picture is which rack from the last picture. There are three ways to decide.

### Way 1: by position (closest one)

- Remember where each rack was in the last picture.
- In the new picture, give each rack the name of the rack that was **closest** to it.
- **Example:** in the last picture the source was at (20, 50) cm and the destination at (60, 50). In the new
  picture there are racks at (20, 50) and (61, 52). The second one is 1 cm from where the destination was and 41
  cm from where the source was, so it is the destination, and it is the one that moved.
- **Small improvement:** if a rack is moving, guess where it should be *now* from its speed, and compare with the
  guess instead of the old spot. The standard formula for this guess is called a *Kalman filter*.
- **With many racks,** a standard method (the *Hungarian method*) pairs them all at once so that no two racks get
  the same name.
- **Good:** simple, fast, and it works for identical racks.
- **Bad:** it fails if a rack jumps far between two pictures (hidden, or carried fast).

### Way 2: by looks (what it looked like a moment ago)

- Besides the position, also compare **what each rack looks like** with how it looked in the last picture: its
  colour, its size, the pattern of tubes in it.
- A small learned model turns each rack's picture into a short list of numbers, a sort of fingerprint. Racks with
  close fingerprints are probably the same rack.
- **Good:** it helps when a rack was hidden for a moment and comes back a bit further away.
- **Bad:** with identical racks holding the same tubes, the fingerprints are the same, so it adds nothing.

### Way 3: a video model (follows each rack through the video)

- Instead of matching one picture to the next with rules, a video model **follows each rack's outline**
  frame after frame.
- It remembers how each rack looked over the last several frames.
- You mark each rack once at the start, and it keeps following it.
- **Good:** the most accurate, and it copes with short hiding and with racks touching.
- **Bad:** slow on a laptop.

Ready-made trackers, and which ways they use:

| Tracker | What it is | Good for us? |
|---|---|---|
| **SORT** | Way 1 only | Yes: simple and fast |
| **ByteTrack** | Way 1, and it also keeps racks the camera is unsure about, so a partly hidden rack is not dropped | Yes: our best first choice |
| **DeepSORT** | Way 1 + Way 2 | Only when the racks or their tubes look different |
| **SAM 2 / SAM 3 video mode** | Way 3 | Accurate; slow on a laptop |

**When the tracker loses a rack** (hidden too long, or out of view), it gives the name back using Approach A's
clues: rack shape, then tube pattern against the map, then closeness. If those cannot decide, it stops: this is
a loophole (see the [overview](../multiple-racks.md#loopholes-what-these-approaches-cannot-solve)).

## Approach A without a tracker

Before each pick and place:

1. Find all racks.
2. Name them with the clues: shape, tube pattern against the map, closeness.
3. Stop if the clues cannot decide (a loophole, see the [overview](../multiple-racks.md#loopholes-what-these-approaches-cannot-solve)).

Slower vision (SAM 3) is fine here.

## 3. Movement

The same as for one rack:

- The target is now **"destination rack, slot 2"**.
- It is worked out from **that rack's** current location: it follows the slot (B), or goes up and retries (A).
- The last millimetres are done by feel.

After every pick and place, the program updates the contents map.

## Good and bad

- **Good:** the standard way. Each part (find, track, move) can be tested on its own, and the naming is clear and
  checkable.
- **Bad:** more parts than for one rack, and Approach B needs fast vision.
