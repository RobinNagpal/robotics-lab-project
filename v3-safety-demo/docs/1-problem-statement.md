# 1. Problem Statement: Keeping People Safe Next to the Robot

## The problem

In [v3](../../v3-centrifuge-loading/README.md), a robot arm loads a centrifuge on a lab bench. In a real lab
the robot is not alone: a technician works at the same bench, and sooner or later reaches in to fetch a tube
or move a rack while the arm is moving. A robot arm is strong and fast enough to hurt someone.

Factories usually solve this with fences, light curtains (beams across an opening) or laser scanners on the
floor. These are simple, certified devices, but they can't tell a hand from a tray, and fences get in the
way of people working next to the robot.

A camera with a **machine-learning (ML) model** can do more: it can see a hand and work out how close it is.
The catch is that nobody can read an ML model's rules, because it learned them from examples. So it is much
harder to show that it is safe.

## Why we built this

DoDAO offers to test ML safety functions for **notified bodies**. A notified body is an organisation an EU
country has approved to check certain products before they can be sold.

From 20 January 2027 the new EU **Machinery Regulation** (2023/1230) applies. It says that a safety part that
uses ML must be checked by a notified body, even if the maker follows every standard (Annex I, Part A, item 5).
But no standard yet says *how* to test ML for safety, so notified bodies need help with exactly that.

So this demo is **a sample of that work**, something a notified body can look at rather than just read about:

1. add one ML safety function to the v3 simulation;
2. test it the way a notified body would ask us to (three test packages);
3. write a sample test report and make a short video.

Step 1 is built and measured. The full tests (step 2) and the report (step 3) come next
([3. Testing](3-testing/3.0-testing-overview.md)).

## Why v3 is a good fit

- **The job is programmed.** v3's arm moves are fixed code, so the only ML that keeps people safe is the one
  we add. That is the exact case the new rule covers.
- **It raises a real "is this in scope?" question.** v3 also uses ML to find the tubes (SAM 3, in Step 0).
  That ML does a task, not a safety function, and a test report has to say so.
- **It is realistic:** a lab bench where a technician may reach in next to a moving arm.
- **It is fast:** MuJoCo runs thousands of moments of the job on this Mac.

## The safety function

**When a person's hand comes too close to the moving robot, slow the arm down or stop it, and let it carry on
once the hand has gone.**

```
 Someone steps up to the bench   ──►  the arm goes to reduced speed (25%)
 A hand comes within the stop distance  ──►  the arm stops gently and waits
 No hand too close for 1 second  ──►  the arm carries on from where it stopped
 The camera or the model fails   ──►  the arm stops (the safe choice)
```

## The rules we set ourselves

- **v3 is not changed.** Everything lives in `v3-safety-demo/`. It imports v3's scene and step code and runs
  them as they are, adding the person, the camera and the safety layer from outside.
- **Only the hand-finding is ML.** Everything after "here is a hand in the picture" is fixed code anyone can
  read and check.
- **The ML can never switch off the other safety checks.** Speed limits, the emergency stop and the floor
  scanner work whatever the model does.
- **Every number can be rerun.** The code, the commands and the results files are all in the folder.

## What counts as success

| | Goal |
|---|---|
| Safe | no touch while the robot is moving, over many reaches with different hands, gloves, speeds and lighting |
| Not in the way | with nobody there, every job finishes exactly as v3 does without the safety feature |
| Traceable | every decision is logged and can be checked; only approved model versions can run |
| Testable | missed hands and false alarms are measured for each condition, with a stated confidence |

## What we can't test here

Real camera images, the real arm's stopping time and distance, a real floor scanner and contact forces all
need the real machine. The report will list them as "not tested: needs the real machine".

## Words used in these docs

| Word | Meaning |
|---|---|
| **ML model** | software that learned its behaviour from examples (here: pictures with hands marked) instead of written rules |
| **Safety function** | something the machine does to keep people safe; if it fails, someone could get hurt |
| **Missed hand** | a hand was too close and the system did not slow or stop the arm. This is the error that hurts people |
| **False alarm** | the system slowed or stopped the arm with no hand there. It costs time, not safety |
| **Closed loop** | the whole system running together in a real job: camera, model, decision, arm, and the arm's moves change what the camera sees next |
| **Notified body** | an organisation an EU country has approved to check products before they are sold, e.g. TÜV or DEKRA |
