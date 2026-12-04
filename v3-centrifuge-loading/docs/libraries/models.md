# The AI Models: Used, Tried and Waiting

This project is for learning how the robotics AI models from big companies are used. This page lists each
model, what it is for, what it costs to run, and where it stands. How each step uses them:
[steps](../solutions/steps.md).

## In short

| Model | Made by | Kind | Where it stands |
|---|---|---|---|
| **SAM 3** | Meta | sees: outlines objects in a picture | **used** in Step 0 |
| **Gemini Robotics-ER 2** | Google | sees and decides: answers questions about a picture, plans | **tried** on 4 scenes in Step 0, then blocked by the API limit |
| **SmolVLA** | Hugging Face (LeRobot) | moves the arm: learns from recordings | **tried** once for Step 1: 0 of 6 |
| **π0.5** | Physical Intelligence | moves the arm: learns from recordings | **not started**: needs a rented GPU |

Every other part of the job is plain code (programmed), not an AI model.

## The models

### SAM 3 (used)

- **What it does:** you give it a picture and a word ("tube", "orange cap") and it outlines every matching
  object. It does not say what an object is, so our own rules decide that from the outline (a cap means a
  sample; the colour inside tells which sample).
- **Where:** Step 0, finding the tubes. Code: `step-0-find/sam.py`.
- **Cost:** free and open. A 3.4 GB download, then about 5 seconds a picture on this Mac.
- **How well:** every tube found and named right on all 20 test scenes.

### Gemini Robotics-ER 2 (tried, then blocked)

- **What it does:** you send it pictures and a question in words; it answers in words and can point at things
  in the picture. Google made it for robots: it plans and calls tools (our code) to do the exact work.
- **Where it was planned:** Step 0 (finding the tubes), Step 2 (explaining the plan, with our solver as a
  tool), Step 5 (checking the final picture) and Step 6 (deciding what to do next and fixing failures).
- **What happened:** in Step 0 it named every tube right on 4 scenes, for about $0.20. Then every call was
  refused: "You exceeded your current quota, please check your plan and billing details". This is a limit on
  the API key's account, to be checked in Google AI Studio. No more calls are made until it is sorted out.
  Code: `step-0-find/gemini.py`.
- **Cost:** about $1 per million tokens (small pieces of words) sent in and $5 per million out (until 31 Dec 2026, then $2 and $10). A whole run
  would cost cents.

### SmolVLA (tried)

- **What it does:** a small "vision-language-action" model: it looks at camera pictures, reads a sentence
  ("put the red sample tube in the balance holder") and answers with the next arm moves.
- **Where:** Step 1, as a first try before π0.5, because it is small enough to train on this Mac.
- **What happened:** trained for 2 hours on 120 recordings of the programmed arm doing Step 1. It learned where
  to go but not how to grip, so it failed all 6 tries. It needs much more training (longer on this Mac, or a
  cloud GPU). Code: `step-1-weigh/learn/`. Write-up:
  [smolvla-first-run.md](../../step-1-weigh/docs/smolvla-first-run.md).

### π0.5 (not started)

- **What it does:** the same idea as SmolVLA, but much bigger and stronger.
- **Where it was planned:** Steps 1 and 4, moving the arm.
- **Why not started:** training it needs a GPU with about 48 GB of memory (this Mac is far from that). Renting
  one costs about $2 an hour. Waiting for cloud credits. It can learn from the same recordings SmolVLA used.

## Why the maths stays in code

Even where Gemini was planned, the exact numbers (the balance, the weights) come from our code, because
language models make mistakes with exact arithmetic. Google describes Gemini Robotics-ER the same way: the
model plans and calls tools; the tools do the exact work.

## Waiting on

- **Gemini:** the API key's quota or billing, in Google AI Studio.
- **π0.5:** a cloud GPU (cloud credits).
