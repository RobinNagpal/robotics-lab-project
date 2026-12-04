# Step 0: Find Everything (Overview)

**The job:** look at the racks and say which cells hold a tube, and what each tube is: a sample (and its
colour), water, or empty.

**Where it is now:** done. **SAM 3** finds every tube and names it right on all 20 test scenes (140 tubes).

![What the robot knows before it looks](../../step-0-find/docs/images/known.png)

*Green: what the robot knows before it looks (the 16 rack cells, the balance holder, the 6 rotor holes). The
question marks: what it must find out.*

## How we got here

1. **The plan: Google's Gemini and one camera.** Gemini Robotics-ER 2 is an AI you can send a picture and ask
   "point to every tube and say what it is". We started with only the overhead camera.
2. **One camera was not enough.** From overhead a tube is about 10 pixels wide and the orange cap hides the
   liquid. Gemini found every tube but got 13 of 24 colours wrong (it read the caps, not the liquid).
3. **We added two cameras on the racks** (one high, one low; see the
   [simulation environment](simulation-environment.md#the-cameras)). With the high rack camera, Gemini named
   every tube right: 24 of 24.
4. **Then Gemini stopped answering.** After 4 scenes (about $0.20), every call came back "You exceeded your
   current quota". The API key's usage limit was reached, so we stopped calling it.
5. **We tried SAM 3 instead.** SAM 3 is a free model from Meta that draws an outline around every object you
   name ("test tube", "orange cap"). It does not say what a tube is, so we added simple rules: a tube with a
   cap is a sample, the main colour inside it is its colour, a blue open tube is water, otherwise it is empty.
   On the high rack camera this is as good as Gemini: every tube right, on all 20 scenes. It runs on this Mac,
   about 5 seconds a picture.
6. **Turning a picture into a place.** The depth picture says how far away each pixel is, so a point in the
   picture becomes a point on the bench. The nearest known rack cell is the tube's cell.

![Racks seen by the high camera](../../simulation-environment/images/racks-high.png)

*The high rack camera: every tube and cap is big, with nothing in front of it. This is the only picture the
whole run uses.*

## An extra we tried: finding tubes that fell over

If a tube is knocked over, it is not in a cell. So we also tried finding a tube anywhere: the outline plus the
depth picture give hundreds of 3D points on the tube's surface, and fitting a cylinder to them gives where it
is and which way it points. It works within about 1 to 2 mm and 2 to 3°. The whole run does not need it yet,
because no tube falls over.

![From outline to pose](../../step-0-find/docs/images/pose.png)

## Read more

- [Approach](../../step-0-find/docs/approach.md): the cameras, the SAM 3 rules, how a point becomes a cell
- [Results](../../step-0-find/docs/results.md): Gemini and SAM 3 side by side, cost, the fallen-tube test
