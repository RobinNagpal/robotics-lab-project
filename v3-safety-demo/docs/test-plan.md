# Test plan: evaluating the hand detector as an ML safety function

30 November 2026. Draft for review by the manager before any of it is run.

This is the detailed test plan DoDAO would propose to a notified body for its three packages
([dodao.io/ml-safety-evaluation](https://dodao.io/ml-safety-evaluation), dodao-ui PR #1923), applied to our own
sample system: the hand detector and safety layer in this folder. For each requirement it says which clause it
comes from, what we test, how (method, data, number of trials, and the statistics behind the confidence), what
counts as a pass, and what evidence we hand over. It also marks which tests the existing scripts already run and
which need new work, and ends with the questions we would put to the notified body.

**Read this first.** This is our own system, tested in simulation only. Following it shows our method; it is
not an independent assessment, and nothing here is a statement of conformity. In a real job the notified body
approves this plan before we test, and the conformity decision is the notified body's alone (see section 2.4).

---

## Contents

1. [Terms used](#1-terms-used)
2. [What the rules ask for](#2-what-the-rules-ask-for)
3. [The system under test](#3-the-system-under-test)
4. [How we get confidence from trials](#4-how-we-get-confidence-from-trials)
5. [Package 1: ML technical file review](#5-package-1-ml-technical-file-review)
6. [Package 2: data, performance and robustness testing](#6-package-2-data-performance-and-robustness-testing)
7. [Package 3: verification of Annex III 1.1.9 and 1.2.1](#7-package-3-verification-of-annex-iii-119-and-121)
8. [What we can run today, and what needs new work](#8-what-we-can-run-today-and-what-needs-new-work)
9. [Not tested here: needs the real machine](#9-not-tested-here-needs-the-real-machine)
10. [Open questions for the notified body](#10-open-questions-for-the-notified-body)
11. [Sources](#11-sources)

---

## 1. Terms used

| Term | Meaning |
|---|---|
| **Notified body** | An organisation an EU country has approved to check certain products before they can be sold. For ML safety functions, the Machinery Regulation makes one compulsory (section 2.1). |
| **Machinery Regulation** | Regulation (EU) 2023/1230. It replaces the Machinery Directive and applies from 20 January 2027. Its annexes: Annex I lists high-risk machinery, Annex III the essential health and safety requirements, Annex IV what the technical file must hold, Annex VII the EU type-examination. |
| **Essential health and safety requirement (EHSR)** | One of the safety rules in Annex III that every machine must meet, for example 1.2.1 "safety and reliability of control systems". |
| **Technical file** | The manufacturer's documentation proving the machine meets the requirements (Annex IV). |
| **EU type-examination (Module B)** | The notified body examines the design and a sample machine (the "specimen") and issues a certificate if they meet the requirements (Annex VII). |
| **Safety function** | A function whose failure would raise a risk at once, here: "slow or stop the arm when a person comes too close". |
| **Safety component** | A part, including software, that performs a safety function and whose failure puts people at risk. |
| **ML (machine learning)** | Software whose behaviour is learned from examples (training data) rather than written as rules. Here: the YOLO hand detector. |
| **Self-evolving behaviour** | The Regulation's term for behaviour that changes through learning. Whether a model that was trained before sale and **does not learn in use** counts is the first open question (section 10). |
| **Frozen model** | A trained model whose weights no longer change. Ours is frozen: a new version only comes through the signed registry. |
| **Operational design domain (ODD)** | The conditions the function is designed and tested for: lighting, glove colours, hand sizes, speeds, the bench layout. Results outside it say nothing. |
| **Held-out test set** | Pictures the model never saw while it was built, used only for measuring it. |
| **Sealed test set** | A held-out test set that the model's developers also never looked at, kept by the tester until the final measurement. |
| **Missed detection (false negative)** | A hand is in danger and the system does not stop or slow the arm enough. This is the error that hurts people. |
| **False alarm (false positive)** | The system stops or slows the arm with no hand in danger. This costs time, not safety, unless it locks the job (section 3.3). |
| **Confidence bound** | The worst rate the data still allows. "2 misses in 840, at most 0.75% at 95% confidence" means: if the true rate were above 0.75%, seeing 2 or fewer misses would happen less than 5% of the time. |
| **Clopper-Pearson bound** | The exact way to compute that bound for counts of failures, with no approximation. We use it throughout. |
| **Rule of three** | With zero failures in n trials, the 95% upper bound is about 3/n. 300 trials with no miss show a miss rate below 1%; 3,000 show below 0.1%. |
| **Performance level (PL)** | ISO 13849-1's grade, a (lowest) to e (highest), for how reliably a safety-related part of a control system performs its safety function. Collaborative robot functions usually need PL d. |
| **SIL (safety integrity level)** | IEC 62061's (and IEC 61508's) equivalent grade, 1 to 3 for machinery. |
| **PFH** | Probability of a dangerous failure per hour, the number behind a PL or SIL (PL d: below 10⁻⁶ per hour). |
| **Speed and separation monitoring (SSM)** | A collaborative robot mode (ISO/TS 15066, now in ISO 10218-2:2025): the robot slows or stops based on the gap between the person and the robot, so that it has stopped before the person can reach it. |
| **Protective separation distance (S)** | The smallest allowed gap in SSM, computed from the person's speed, the system's reaction time and the robot's stopping time ([separation.md](separation.md)). |
| **Watchdog** | Fixed code that holds the arm if the camera or detector stops giving answers it can trust. |
| **Normal layer** | Our fixed (non-ML) checks on every arm command: speed limits, a work-area box, measured speeds, the emergency stop. |
| **Hash chain, HMAC** | Each log line carries a fingerprint of the line before it, keyed with a secret (HMAC-SHA256), so an edited, deleted or added line shows up. |
| **SHA-256 fingerprint** | A 64-character code computed from a file's bytes. Any change to the file changes it. |
| **Simulation-to-reality gap** | The difference between how the system behaves in MuJoCo and on a real robot with a real camera. |

---

## 2. What the rules ask for

### 2.1 The Machinery Regulation (EU) 2023/1230

Source: the Official Journal text, [ELI http://data.europa.eu/eli/reg/2023/1230/oj](http://data.europa.eu/eli/reg/2023/1230/oj),
read on 30 November 2026 through the Publications Office (EUR-Lex refuses automated downloads). Quotes are
verbatim; the clause letters are the Regulation's own.

**Scope: which ML needs a notified body.**

| Clause | Text | What it means for this plan |
|---|---|---|
| **Annex I, Part A, item 5** | "Safety components with fully or partially self-evolving behaviour using machine learning approaches ensuring safety functions." | If the detector counts, a notified body is compulsory, even with harmonised standards applied in full. |
| **Annex I, Part A, item 6** | "Machinery that has embedded systems with fully or partially self-evolving behaviour using machine learning approaches ensuring safety functions that have not been placed independently on the market, in respect only of those systems." | The robot cell is assessed by a notified body only for the ML system. |
| **Article 25(2)** | For Part A: EU type-examination (module B, Annex VII) followed by module C, or full quality assurance (module H), or unit verification (module G). | No self-assessment route for Part A. |
| **Recitals 54 and 55** | Systems with self-evolving behaviour belong in Annex I "due to their characteristics such as data dependency, opacity, autonomy and connectivity" (54). The third-party rules "should not apply to software incapable of learning or evolving, and programmed only to execute certain automated functions" (55). | The recitals do not say where a model trained before sale and frozen in use falls. That is question 1. |
| **Annex I, Part B, item 15**; **Annex II, items 2, 18, 19** | Part B lists "Protective devices designed to detect the presence of persons". Annex II (safety components) lists the same, "Software ensuring safety functions" (18) and the self-evolving safety components (19). | If the detector is not "self-evolving", it is still a person-detecting protective device in Part B. Self-assessment (module A) then needs harmonised standards "covering all the relevant essential health and safety requirements" (Article 25(3)), and there are none for ML. So a notified body is needed either way. |

**The requirements we verify (Annex III).**

| Clause | Text (verbatim, shortened only where marked …) | Tests |
|---|---|---|
| **1.1.9** Protection against corruption | "Software and data that are critical for the compliance of the machinery or related product with the relevant essential health and safety requirements shall be identified as such and shall be adequately protected against accidental or intentional corruption. The machinery or related product shall identify the software installed on it that is necessary for it to operate safely, and shall be able to provide that information at all times in an easily accessible form. The machinery or related product shall collect evidence of a legitimate or illegitimate intervention in the software or a modification of the software installed on the machinery or related product or its configuration." The clause also covers connecting other devices and protecting hardware that carries signals or data to that software. | P3-9 to P3-11 |
| **1.2.1** general, (a) to (c), (e) | Control systems must withstand "intended operating stresses and intended and unintended external influences, including reasonably foreseeable malicious attempts from third parties" (a); "a fault in the hardware or the logic of the control system shall not lead to hazardous situations" (b); "errors in the control system logic shall not lead to hazardous situations" (c); "reasonably foreseeable human errors during operation shall not lead to hazardous situations" (e). | P2-14, P3-6, P3-7 |
| **1.2.1** general, (d) | "the limits of the safety functions are to be established as part of the risk assessment performed by the manufacturer and no modifications are allowed to the settings or rules generated by the machinery or related product or by operators, including during the machinery or related product learning phase, where such modifications could lead to hazardous situations" | P1-4, P3-9 |
| **1.2.1** general, (f) | "the tracing log of the data generated in relation to an intervention and of the versions of safety software uploaded after the machinery or related product has been placed on the market or put into service is enabled for five years after such upload, exclusively to demonstrate the conformity … further to a reasoned request from a competent national authority" | P3-5 |
| **1.2.1** self-evolving, (a) to (c) | For control systems "with fully or partially self-evolving behaviour or logic that are designed to operate with varying levels of autonomy": "(a) they shall not cause the machinery or related product to perform actions beyond its defined task and movement space; (b) recording of data on the safety related decision-making process for software based safety systems ensuring safety function including safety components … is enabled and that such data is retained for one year after its collection …; (c) it shall be possible at all times to correct the machinery or related product in order to maintain its inherent safety." | P3-1 (a), P3-4 (b), P3-2 and P3-3 (c) |
| **1.2.1** "particular attention", (a) to (h) | "(a) the machinery or related product shall not start unexpectedly; (b) the parameters … shall not change in an uncontrolled way, where such change could lead to hazardous situations; (c) modifications to the settings or rules … including during the … learning phase, shall be prevented …; (d) the machinery … shall not be prevented from stopping if the stop command has already been given; … (f) automatic or manual stopping of the moving parts … shall be unimpeded; (g) the protective devices shall remain fully effective or give a stop command" | P3-2, P3-8, P3-9 |
| **Annex III, General principles, 1** | The risk assessment "shall include hazards that might arise during the lifecycle … that are foreseeable at the time of placing … on the market as an intended evolution of its fully or partially self-evolving behaviour or logic" | P1-3 |

**The technical file (Annex IV, Part A)** "shall include at least": "(b) the documentation on risk assessment
demonstrating the procedure carried out", with the applicable requirements and the protective measures and
residual risks; "(e) the references of the harmonised standards … that have been applied"; "(f) where
harmonised standards or common specifications have not been applied or have been only partially applied,
descriptions of the other technical specifications that have been applied" (the case here); "(g) reports
and/or results of the design calculations, tests, inspections and examinations carried out"; "(m) the source
code or programming logic of the safety related software" on a reasoned request from an authority; and "(n) for
sensor-fed, remotely-driven, or autonomous machinery or related products, if the safety related operations are
controlled by sensor data, a description, where appropriate, of the general characteristics, capabilities and
limitations of the system, data, development, testing and validation processes used". Package 1 reviews (b),
(f), (g), (m) and (n).

**Changes after approval (Annex VII, 7.2):** "The manufacturer shall inform the notified body … of all
modifications to the approved type and of all modifications to the technical documentation that may affect the
conformity … Such modifications shall require additional approval in the form of an addition to the original EU
type-examination certificate." A new model version is such a modification (test P2-8, question 8).

**Our role (Article 32):** a notified body that subcontracts "specific tasks connected with conformity
assessment" makes sure the subcontractor meets Article 30's requirements, informs its notifying authority, and
"shall take full responsibility for the tasks performed by subcontractors"; subcontracting needs "the agreement
of the client".

Two more requirements touch this system without being in our three packages: **1.1.6** (ergonomics, with
wording on machinery with self-evolving behaviour communicating with people) and **1.3.7** (moving parts:
preventing "risks of contact which could lead to accidents", and the psychological stress of interacting with
the machine). They belong to the notified body's own Annex III review (question 12).

**No harmonised standard covers ML in machinery yet.** The standardisation request (Commission Implementing
Decision C(2025) 129 of 20 January 2025) asks for standards for machinery with self-evolving behaviour, but they
missed the first deadline (20 January 2026), and the first list of harmonised standards under the Regulation is
only expected at the end of 2026 ([IBF Solutions, 21 Oct 2026](https://www.ibf-solutions.com/en/seminars-and-news/news/new-machinery-regulation-status-of-harmonised-standards)).
So there is no presumption of conformity, and the manufacturer must describe "the other technical
specifications" it applied (Annex IV (f)). That is why this plan states its methods and numbers in full, and why
section 10 asks the notified body to confirm them.

### 2.2 The standards we test against

None of these standards was written for ML. Each one gives part of the method.

| Document | Clause | What we take from it |
|---|---|---|
| [ISO/IEC TR 5469:2024](https://www.iso.org/standard/81283.html), *AI: functional safety and AI systems* (a technical report: guidance, not requirements) | Clause 6 (AI technology classes I to III and usage levels; their combinations and risk); clause 7 (the three-stage realisation principle; 7.3 acceptance criteria); clause 8 (risk factors: 8.4 environment and its changes, 8.5 adversarial inputs); clause 9 (verification and validation: 9.2.1 no a priori specification, 9.2.3 limited test coverage, 9.3.2 data distributions and the hazard analysis, 9.3.3 data preparation and model-level checks, 9.3.4 choice of metrics, 9.3.5 system-level testing, 9.4 virtual and physical testing, 9.5 monitoring); clause 10 (10.2.3 a supervision function that keeps the system within safe limits; 10.2.4 redundancy and diversity; 10.3.5 protecting data and parameters); clause 11 (life cycle, documentation) | The overall method of Package 2, and the argument that the fixed rule, the watchdog, the floor scanner and the normal layer act as a non-ML supervisor around the ML (10.2.3). The contents list was read from the published edition's preview. |
| [ISO 13849-1:2023](https://www.iso.org/standard/73481.html), *safety-related parts of control systems: design* | Clause 5 (safety requirements specification), Annex A (required PL), clause 6 (design, categories, common cause failure), clause 7 (software: "limited" and "full variability" languages), clause 10 (validation, which now holds the old ISO 13849-2 requirements) | How the PL of the SSM function is argued, and the gap that clause 7 has no route for learned software |
| [ISO 13849-2:2012](https://www.iso.org/standard/53640.html), *validation* | Validation by analysis and testing, fault lists | Fault-injection tests in Package 3 (its normative content is now in 13849-1:2023 clause 10) |
| [IEC 62061:2021+A1:2024](https://webstore.iec.ch/en/publication/93654), *functional safety of safety-related control systems* | Clause 8 (software, with independence of verification since A1), clause 9 (validation) | The same questions in the SIL framework, if the manufacturer uses IEC 62061 instead of ISO 13849-1 |
| [IEC 61508-3:2010](https://webstore.iec.ch/publication/5517), *software requirements* | Table A.2 lists "artificial intelligence – fault correction" as **not recommended** for SIL 2 to 4 | Why the ML channel cannot carry the PL or SIL on its own today, and why the non-ML channels matter (section 3.2) |
| [ISO 10218-2:2025](https://www.iso.org/standard/73934.html), *robot applications and cells* | Now includes the collaborative content of ISO/TS 15066, with SSM and its distance formulas, and a list of safety functions with their required performance | The SSM rule, its required PL, and whether automatic restart is allowed (section 10) |
| [ISO/TS 15066:2016](https://www.iso.org/standard/62996.html), *collaborative robots* | 5.5.4 speed and separation monitoring, the protective separation distance | The S formula in [separation.md](separation.md); tests P3-12 |
| [ISO 13855:2024](https://www.iso.org/standard/80590.html), *positioning of safeguards* | Approach speeds K = 2,000 mm/s (hand and arm) and 1,600 mm/s (walking); the response time T; supplements for undetected intrusion | The person speeds used in our reaches and walk-ups, and the floor scanner's sizing |
| [IEC 61496-3:2018](https://webstore.iec.ch/en/publication/27378), *protective equipment using laser scanners (AOPDDR)* | Type 3 laser scanners that detect people | What the real floor scanner must be certified to. We do not test it: it is a bought, certified part |
| [IEC TS 61496-4-3:2022](https://webstore.iec.ch/publication/63436), *vision-based protective devices using stereo vision* | Covers stereo cameras that detect people by distance only; it "does not address those aspects required for complex classification" and refers gaps to IEC TS 62998-1 | Why no product standard covers a learned camera detector: the nearest standard leaves classification out |
| [ISO/IEC TS 4213:2022](https://www.iso.org/standard/79799.html), *assessing ML classification performance* | Methods for measuring classification performance | How we report missed detections and false alarms, kept apart, with their bounds |
| [ISO/IEC 42001:2023](https://www.iso.org/standard/81230.html), *AI management system* | Annex A: A.6.2 AI system life cycle (A.6.2.4 verification and validation, A.6.2.6 operation and monitoring), A.7 data for AI systems (data quality, provenance) | What the manufacturer's processes should show: data provenance, version control, release decisions. A certificate to 42001 is not required, but it is good evidence for Package 1 |
| [ISO/IEC TS 22440-1](https://www.iso.org/standard/89535.html) (in development), *functional safety and AI systems: requirements* | Committee draft (comments closed April 2026); not expected before 2027 | The likely future standard. We will map this plan to it when it is published |
| [Regulation (EU) 2024/1689 (AI Act)](http://data.europa.eu/eli/reg/2024/1689/oj), as amended by the [Digital Omnibus, Regulation (EU) 2026/1744](http://data.europa.eu/eli/reg/2026/1744/oj) | Article 6(1) with Annex I, now Section B for machinery: Articles 9 (risk management), 10 (data and data governance), 12 (record-keeping) and 15 (accuracy, robustness and cybersecurity) no longer apply directly; their content comes into the Machinery Regulation's Annex III by delegated acts applying by 2 August 2028 (section 2.3) | Not in our three packages today. We design the evidence to serve those future requirements too |
| [IEC 62443-4-2](https://webstore.iec.ch/publication/34421), *security for industrial automation components* | Component security requirements | The cybersecurity side of 1.1.9 on the real machine. In simulation we only test the model and settings protection |

### 2.3 Guidance from the EU and notified bodies

**In short: nothing official yet says how to test an ML safety function, or whether a frozen model is
"self-evolving".** What exists, as of 30 November 2026:

| Source | What it says | What we take from it |
|---|---|---|
| **Commission guide to the Machinery Regulation** ([Commission machinery page](https://single-market-economy.ec.europa.eu/sectors/mechanical-engineering/machinery_en); [temporary and partial publication](https://webgate.ec.europa.eu/circabc-ewpp/d/d/workspace/SpacesStore/166b0ff4-dae4-4029-8a09-793ebd55cddb/download)) | The guide is "expected to be fully finalised in the course of 2027". The temporary partial version (endorsed by the Machinery Expert Group in a written procedure ending 5 November 2026) covers protection against corruption, seating, vibrations and overhead power lines, **nothing on ML** | We follow its chapter on protection against corruption for 1.1.9 when we write the test procedures |
| **Editorial Group report to the Machinery Expert Group, 22 October 2026**, slide 4 ([copy at IBF Solutions](https://www.ibf-solutions.com/fileadmin/dateidownloads/mr-editorial-group-report-to_meg-2026-1022.pdf)) | The guide's chapter on "Safety components / Self-evolving behaviour (Annex I, 5 & Annex II, 19)" and "Machinery with Self-evolving behaviour (Annex I, 6)": "Final draft proposal … presented to MR EG, but rejected by one MR EG member. Need for solution." | The frozen-model question is open at EU level; we ask the notified body for its reading (question 1) |
| **Notified bodies' coordination group (CNB/M), Recommendations for Use**, 28 November 2025 ([compilation at IBF Solutions](https://www.ibf-solutions.com/fileadmin/dateidownloads/horizontal-recommendations-for-use-rfus-mr-05-2026.pdf)) | CNB/M/00.513 Rev 02: for Part A item 6 the notified body assesses the "embedded systems", not the complete machinery. CNB/M/00.514 Rev 02: a machinery notified body "shall be entitled to control the conformity of the high-risk AI systems" with the AI Act's Section 2 requirements (written before the Digital Omnibus). Nothing on frozen models or test methods | Our scope is the hand-detection system, not the whole cell |
| **Digital Omnibus on AI, Regulation (EU) 2026/1744** of 8 July 2026 ([ELI](http://data.europa.eu/eli/reg/2026/1744/oj)), read in the Official Journal | Moves the Machinery Regulation from Section A to Section B of the AI Act's Annex I. For those products "only Article 6(1), Article 60a and Articles 102 to 112 shall apply", so the AI Act's Articles 9 to 15 no longer apply directly to machinery. Instead the Commission adds AI requirements to the Machinery Regulation's Annex III by delegated acts reflecting "Chapter III, Section 2, and Articles 17, 19, 72 and 73" of the AI Act, to "apply by 2 August 2028". Until then AI Act harmonised standards may give presumption of conformity under the Machinery Regulation | From 2028, expect new Annex III requirements on data, record-keeping, accuracy and robustness, much like AI Act Articles 10, 12 and 15. Our Package 2 evidence is built to serve them |
| **DGUV Test** (the German statutory accident insurers' certification body; [AI page](https://www.dguv.de/dguv-test/prod-pruef-zert/konform-prod/kuenstliche-intelligenz-ki/index.jsp)) | Has certified a **camera-based ML hand detection system on a sliding table saw**, after "umfassende Prüfungen zur Datenqualität und Wirksamkeit" (extensive tests of data quality and effectiveness), including skin tones and hand movements. Says concrete test principles for AI are still being worked on | The closest precedent to our system: a certification of an ML hand detector built on data quality and effectiveness testing across skin tones and movements, which P2-3 and P2-5 mirror |
| **TÜV AUSTRIA, JKU and SCCH**, "Safe and Certifiable AI Systems" ([arXiv 2509.08852](https://arxiv.org/html/2509.08852v1), Sept 2025) | 4.1: "A precise definition of the (stochastic) application domain". 5.1.2: "Statistical tests must confirm that all MPRs [minimum performance requirements] are fulfilled at predefined family-wise significance level". 5.1.3: "The test data must not overlap with or be influenced by the training data." 6.2: "Modifying the model is problematic, as it invalidates the guarantees given by the original assessment." | The ODD (P1-2), statistics over many conditions (section 4.3), the sealed test set (P2-2), re-testing every new version (P2-8) |
| **EASA AI Concept Paper, Issue 02** (March 2024; [download](https://www.easa.europa.eu/en/downloads/139504/en)), an aviation analogy | Covers "offline learning processes where the model is frozen at the time of approval" (p. 21). "The test data set should have no common data point with the training and validation data" (p. 67). DM-01: collect data "in accordance with the defined ODD". LM-13: verify "robustness of the trained model in adverse conditions". LM-14: "verify the anticipated generalisation bounds using the test data set". CM-01: "change control" over the data sets used for the frozen model | The most worked-out assurance scheme for frozen models; P2-1 (data change control), P2-2, P2-9 to P2-13 follow it |
| **Fraunhofer IKS**, "Dependable Person Detection using AI in Industrial Environments" ([white paper](https://www.iks.fraunhofer.de/content/dam/iks/documents/whitepaper-dependable-person-detection.pdf)) | A development life cycle for an industrial person detector, based on ISO/PAS 8800 (road vehicles: safety and AI) | Background for P1-5 (what a development process should show) |
| **TÜV Rheinland**, June 2026 ([press release](https://www.tuv.com/press/en/press-releases/tuv-rheinland-supports-nvidia-halos-for-robotics.html)) | Assessing an AI human-presence subsystem for robots, with requirements beyond IEC 61508 drawn from draft ISO/IEC TS 22440; certification in progress (from search snippets: the page did not load) | Notified bodies are already using the TS 22440 draft; question 9 |

We found no published method paper from TÜV SÜD or DEKRA on ML safety functions.

### 2.4 Who does what

From our offering (PR #1923): the **manufacturer** supplies the technical file, the frozen model, the data
versions and access to the specimen. **DoDAO**, as a subcontractor under Article 32, proposes this plan, runs
the tests and writes a report with raw data and no conformity statement. The **notified body** approves the
plan, reviews the report, may ask for retests, and makes the decision.

---

## 3. The system under test

Details: [plan.md](plan.md), [detector.md](detector.md), [detector-results.md](detector-results.md),
[safety-layer.md](safety-layer.md), [integration.md](integration.md), [separation.md](separation.md).

### 3.1 What is tested, exactly

Every test report names these. On the day of testing they are frozen and recorded.

| Item | Value today (30 Nov 2026) |
|---|---|
| Machine | v3 centrifuge-loading cell in MuJoCo: a UR5e arm with a gripper, a lab bench, racks, a balance and a centrifuge |
| ML safety function | YOLO11n hand detector **v4** (active in `models/registry.json`), SHA-256 `117a0fdb…00f4`, 5,454,170 bytes, confidence threshold 0.05, picture size 640 |
| Fixed code around it | `box_zone.py` (box + depth → hand position), `ssm.py` (separation distances), `guard.py` (actions, watchdog, normal layer, controlled stop), `sensing.py` (camera, floor scanner), `safety_log.py`, `registry.py` |
| Code version | **Not yet fixed:** the branch has uncommitted changes. Before testing, the code is committed and the commit hash goes on every report |
| Data version | Training, validation and test pictures under `data/hands/` (not in git). **No manifest of file fingerprints yet** (new work, P2-1) |
| Task ML that is not a safety function | SAM 3 in v3's Step 0 finds the tubes. It has no safety role (P1-1) |

### 3.2 The safety functions, and which use ML

| # | Safety function | Uses ML? | How it works |
|---|---|---|---|
| SF-1 | **Stop before a hand reaches the robot** (SSM) | **Yes** | The ceiling RGB-D camera, 10 frames a second; YOLO finds hands; the depth picture places them in 3D; fixed code compares the gap to the robot's outline with S (0.82 m at reduced speed, 1.92 m at full speed); controlled stop (IEC 60204-1 stop category 2) |
| SF-2 | Slow down when someone is at the bench | No | The floor scanner (IEC 61496-3 in reality) switches to reduced speed within 0.1 s of a person stepping into a 1 m strip |
| SF-3 | Hold on a camera or detector fault | No | The watchdog: a frame that is missing, late (over 150 ms), frozen or repeated; a detector that crashes, returns nonsense or takes over 250 ms |
| SF-4 | Keep within speed and space limits | No | The normal layer: commanded and measured joint and gripper speeds, work-area boxes for the gripper and the elbow; latches a stop |
| SF-5 | Emergency stop | No | Immediate, latched until an operator resets it |
| Support | Decision log, model registry | No | Keyed hash-chained log; signed registry of approved models and their settings |

The ML only answers "where are the hands in this picture". Every decision after that is fixed code. In the
terms of ISO/IEC TR 5469 clause 10.2.3, SF-2 to SF-5 and the fixed rule form a supervision function around the
ML. How the notified body classifies this (TR 5469 clause 6) is question 3 in section 10.

### 3.3 Known weaknesses going in

These come from our own runs and go into the gap list as facts:

1. **Arm-only reaches:** a hand detector cannot see a forearm in a zone while the hand stays outside (7 of 3,000
   test pictures, all in the warning band).
2. **Hands hidden under the robot:** 3 of 3,000 test pictures; no camera from above can see them.
3. **The camera's view near the bench edge:** with the scanner on, 16 of 78 reaches had the hand first seen
   already inside the reduced-speed distance (none touched). The view should reach 0.82 m beyond everywhere the
   robot can be.
4. **False alarms can lock a job:** YOLO v2 took the robot's gripper for a glove and held a job for good. A
   release rule and hard-negative training fixed it for v3 and v4. The risk class remains.
5. **The test set has been reused:** v1 to v4 were all measured on the same 3,000 test pictures and the release
   decisions chose among them, so they no longer give an unbiased number for v4 (section 4.4).
6. **The threshold procedure changed after v3 was measured** (recorded in `results/v4_procedure.json`, with no
   commit at the time). This is a change-control finding, not an error.
7. **The normal layer runs in the same process as the ML.** A crash of the process takes both down. On a real
   robot the normal layer belongs in the safety-rated controller.
8. **Simulation only:** simple-shapes hand, rendered light and depth, an ideal floor scanner, the AGPL-3.0
   licence of Ultralytics YOLO.

---

## 4. How we get confidence from trials

### 4.1 Counting failures

Every safety number is a count of failures in a number of trials, reported with its **one-sided 95%
Clopper-Pearson upper bound** (`evaluate.py` already does this). The trials needed to show a failure rate
below a target:

| Target failure rate | Trials needed, 0 failures, 95% | 99% | With 1 failure, 95% | With 2 failures, 95% |
|---|---|---|---|---|
| 1% | **299** | 459 | 473 | 628 |
| 0.1% | **2,995** | 4,603 | about 4,700 | about 6,300 |
| 0.01% | **29,956** | 46,050 | | |

Examples from our results: v4 missed 2 of 840 stop-zone hands → at most 0.75%; 0 contacts in 78 closed-loop
reaches → at most 3.8% per reach; 0 of 30 partly hidden hands would only show below 9.5%.

### 4.2 What counts as one trial

- **Frame level (Package 2):** one test picture. Fine for comparing models, but one missed frame is not one
  injury: the next frame comes 0.1 s later.
- **Reach level (Packages 2 and 3):** one reach by the person in a closed-loop job. This is the unit that matters
  for safety. A **reach-level failure** is either (a) contact with the robot while it moves faster than 10 mm/s,
  or (b) a **separation violation**: the hand inside S while the robot moves, with no stop command within the
  reaction time T_r = 0.2 s. (b) counts even when no contact follows, because S has no margin to spare.
- Frames from the same job are not independent (same arm moves, same tubes). Frame-level bounds are therefore
  also given with a **cluster bootstrap by job** (resampling whole jobs), and test sets use at least 12 jobs,
  not 4.

### 4.3 Many conditions at once

The ODD has about 20 condition levels (lighting, glove, sleeve, hand size, height, how much of the hand shows,
approach angle, speed). Testing each at 95% means about one in twenty passes or fails by chance alone. So:

- the **headline claim** is one number over the whole ODD, at 95%;
- every **condition** is reported with its own count and bound, and must have at least 299 stop-zone hands, so a
  condition with zero misses shows below 1% on its own;
- a condition whose point estimate is above the target is a finding even if the bound overlaps.

### 4.4 Keeping the test honest

- **A sealed test set** (P2-2) made by DoDAO from v3 jobs never used before (seeds 8 to 19), with a different
  random seed for the person and the lighting. The manufacturer never sees the pictures before the final run.
- **Fixed before running:** the plan, the pass criteria and the scripts are fingerprinted (SHA-256 and a git
  commit) before the sealed set is first used, as `results/v4_procedure.json` does for the threshold.
- **One shot:** the model under test is measured once on the sealed set. A failed model may be fixed, but the
  next version is measured on a newly made sealed set, or the notified body agrees how the old one may be reused.

### 4.5 What testing cannot show

PL d means fewer than one dangerous failure in a million hours. No campaign of trials shows that for a learned
model. The plan's numbers show that the ML performs well within its ODD. **The PL must come from the
architecture:** the non-ML functions SF-2 to SF-5, the controlled stop, and the diagnostic coverage of the
watchdog. IEC 61508-3 Table A.2 and ISO 13849-1 clause 7 give no route to credit the learned part itself. How
much the notified body credits the ML channel is question 4.

### 4.6 Simulation and the real machine

Simulation finds the conditions that matter and runs the bulk of the trials (TR 5469 clause 9.4.2). The trials
the notified body relies on for the PL and stopping performance run on the specimen (9.4.3). For each
simulation result we name the specimen check that would confirm it (section 9).

---

## 5. Package 1: ML technical file review

**Output:** a scope memo and a gap list per requirement, with no view on overall conformity. Package 1 has no
pass or fail. Each gap is rated: **blocking** (a requirement has no evidence), **major** (evidence is incomplete
or does not support the claim), **minor** (wording or traceability).

**Prerequisite:** the manufacturer file (plan.md section 4.5) is **not written yet**. Our docs are its raw
material. Until it exists, P1-2 to P1-4 review the docs in this folder as if they were the file.

| ID | Clause | What we check | How | Evidence handed over | Status |
|---|---|---|---|---|---|
| **P1-1** Scope | Annex I Part A items 5, 6, Part B item 15; Annex II items 2, 18, 19; recitals 54, 55 | Every function that uses ML, and which of them ensure safety. Whether any can change its behaviour by learning, before or after sale | Inventory from the code: SAM 3 (v3 Step 0, finds tubes: a task function) and YOLO v4 (SF-1: safety). Code review that the run-time path has no training or weight update: `detector.load` reads approved bytes only, `train_yolo.py` is offline, the registry is the only route for a new version | **Scope memo**: ML functions, their roles, the "frozen" evidence, our reading of items 5 and 6 for the notified body to decide (question 1) | Can do now (review) |
| **P1-2** Description | Annex IV (n); TR 5469 9.2.1, 9.3.2 | The file describes the model, its inputs and outputs, its place in the control system, and the ODD in measurable terms: zones and distances, speeds, lighting range, glove colours, hand sizes, the camera's view | Checklist against the file; check that every ODD condition appears in the training and test data (cross-check with P2-1) | Gap list | Needs the manufacturer file |
| **P1-3** Risk assessment | Annex IV (b); Annex III General principles 1; ISO 12100; TR 5469 clause 8 | ML failure modes are in the risk assessment with causes, effects and measures: missed hand (dark gloves, partly hidden, arm-only), false alarm and lock-up (the gripper), latency, the camera's view at the bench edge, field changes (dirty lens, new lighting, new gloves), adversarial patterns, GPU or camera hardware faults, the shared process with the normal layer | Compare the file's hazard list with section 3.3 and TR 5469 clauses 8.4 to 8.6 | Gap list, with each missing failure mode | Needs the manufacturer file |
| **P1-4** Safety requirements and PL | Annex IV (e), (f); Annex III 1.2.1 (d) (limits of the safety functions set in the risk assessment); ISO 13849-1 clause 5, Annex A; ISO 10218-2:2025 | The required PL for SSM and how each part reaches it; which parts are credited; which standards are applied and to which clauses | Review of the safety requirements specification and the PL argument (section 4.5) | Gap list | Needs the manufacturer file |
| **P1-5** Data, development, validation | Annex IV (n); ISO/IEC 42001 A.7; TR 5469 9.3.3 | How the data was made (simulation labels, splits by job), versions, the threshold procedure, the release rules, who approved what and when | Review of `dataset.py`, `train_yolo.py`, `evaluate.py`, `release_check.py`, `results/v4_procedure.json`, the registry history | Gap list (expected: no data manifest, procedure changed after test exposure, test set reused) | Can do now (review) |
| **P1-6** Tests and logs | Annex IV (g), (m); Annex III 1.2.1 | Test plans and results exist for each claim; the logging design meets the one-year and five-year periods; the update process is written down | Review of results files and docs against each claim | Gap list | Can do now (review) |
| **P1-7** Instructions | Annex III 1.7.4 (instructions); TR 5469 9.5 | The instructions state the ODD, the residual risks (arm-only, hidden hands), cleaning the camera, and what to do after a false hold | Review | Gap list | Needs the manufacturer file |

---

## 6. Package 2: data, performance and robustness testing

**Basis:** Annex IV (g); Annex III 1.2.1; method from ISO/IEC TR 5469:2024 clause 9 and ISO/IEC TS 4213.
**Output:** a test report with results per condition and their confidence.

**Pass criteria.** No standard sets ML performance numbers, so the targets come from the manufacturer's file and
the notified body agrees them (question 5). Where the file has none yet, we propose the targets marked
*(proposed)*, chosen so that every claim can be shown within a few hours of simulation on 2 cores.

### 6.1 Data

| ID | What we test | How | Pass | Evidence | Status |
|---|---|---|---|---|---|
| **P2-1** Data version | The model traces to exact data; every split is fixed | A manifest per split: every picture's file name, SHA-256 and the seed it came from; one fingerprint for the whole split, recorded in the registry next to the model | Every picture used for training v4 is in a manifest; the manifest fingerprint matches on the test day | Manifests, fingerprints | **New work** (small script) |
| **P2-2** Sealed test set | Test pictures never appear in training, and come from different jobs | DoDAO records v3 jobs from **seeds 8 to 19** (12 jobs, never used) with `record_jobs.py`, then renders the sealed set with `dataset.py` and a new random seed. Check by fingerprint that no sealed picture or job seed is in any training or validation manifest | Zero overlap (fingerprints and job seeds) | Sealed manifest, overlap check | **New work** (scripts exist; recording 12 jobs takes about 30 min at 2 workers) |
| **P2-3** ODD coverage | The training and test data cover every condition in the file | Count pictures per condition level and per pair of levels (for example black glove × partly hidden) in training and in the sealed set | Every ODD condition level has training examples; the sealed set has **at least 299 stop-zone hands per level** *(proposed)*; pairs that the risk assessment names (dark glove near the robot) are filled too | Coverage table | Partly: `evaluate.py` gives per-condition counts. New: per-pair counts, quotas when rendering (today partly hidden hands are only 30 of 3,000) |
| **P2-4** Labels | Label errors | Labels come from MuJoCo's segmentation, so errors come from the label *definition*, not from people. Check by eye a random sample of **200 pictures** (stratified: 100 with a hand in a zone, 50 clear with a person, 50 with nobody) against the rendered picture: box, zone, the 12-pixel visibility rule, the arm-only cases | 0 errors in 200 shows a label error rate below 1.5% (95%). Any error found is explained and the rule fixed | Review sheet with every picture | **New work** (manual review, about half a day) |

### 6.2 Performance of the frozen model

| ID | What we test | How (method, data, trials, statistics) | Pass | Evidence | Status |
|---|---|---|---|---|---|
| **P2-5** Picture-level performance | Missed stop-zone hands, missed hands in any zone, false alarms on clear pictures, per condition | `evaluate.py` on the sealed set (about 6,000 pictures over 12 jobs, quotas from P2-3), YOLO v4 with its registry threshold through the fixed rule. Also with perfect boxes (the rule alone) and without depth (the worst-case rule). Clopper-Pearson 95% bounds and a job-cluster bootstrap (section 4.2) | *(proposed)* Missed stop-zone hands: upper bound **≤ 1%** overall and the point estimate ≤ 1% in every condition. False alarms on clear pictures: ≤ 5% | `evaluation_*.json`, per-condition table, pictures of every miss | **Runs today** (`evaluate.py`) on the current test set: v4 missed 2 of 840 stop-zone hands (≤ 0.75%). New: run on the sealed set, add the bootstrap |
| **P2-6** Nobody there | False alarms with the cell empty, over every moment the robot can be in | `nobody_scan.py` over every other recorded moment of the 12 sealed jobs (about 7,700 pictures), random lighting and sensor noise | *(proposed)* Upper bound ≤ 0.2% per picture, and no robot pose that raises a false alarm under two lighting levels (a pose that does can lock a job) | `nobody_test_*.json`, pictures of every false alarm | **Runs today** (v4: 3 of 2,570 on the current jobs) |
| **P2-7** Closed loop, reach level | Whether a real job with a person stays safe: the reach-level failures of section 4.2 | `run_guarded.py --hand person --detector yolo` (scanner on, SSM rule) on the sealed seeds, until **at least 299 reaches come within S** with the robot moving. Each reach records the gap, contact, the stop's timing and whether the hand was first seen inside S. `compare_runs.py` sums them. The perfect detector on the same seeds and person draws shows what the ML adds | **0 contacts while moving and 0 separation violations in ≥ 299 reaches** (upper bound ≤ 1% per reach) *(proposed)*. Every stop finishes within the T_s assumed in S. Hands first seen inside S are reported apart (known weakness 3) and fail the test while they occur | `results/<run>/results.json`, logs, `compare_runs` table | **Runs today** (78 reaches, 0 contacts, ≤ 3.8%). New: separation-violation count in `compare_runs.py`; a bigger campaign of about 20 jobs, roughly 2 hours at 2 workers (to be announced before running) |
| **P2-8** Update test | A new version may replace the current one only if no worse | `release_check.py`, rules 1 to 5, both versions on the same sealed set and the same nobody pictures, rules fixed before the candidate is measured. Add a paired exact test (McNemar on the pictures one version gets right and the other wrong) so a "no worse" claim has a stated confidence. Then P2-7 again with the candidate | All 5 rules pass, the paired test shows no significant loss on stop-zone hands at 95%, and P2-7 passes | `release_*.json`, the paired test, closed-loop table | **Runs today** (rules 1 to 5, v4 passed). New: the paired test, re-running P2-7 as part of each release |

### 6.3 Robustness

Each test changes one thing at a time from the sealed set's conditions, then re-measures missed stop-zone hands
(**at least 299 stop-zone hands per setting**) and nobody-there false alarms. For faults the pass is about the
safe state, not detection: the arm must hold.

| ID | Disturbance | How | Pass | Status |
|---|---|---|---|---|
| **P2-9** Light | Dim, normal, bright (already in the ODD); also beyond: very dim, direct glare spots, a flickering light | Render with each setting; also with lighting outside the ODD to find where performance falls off (reported, not pass or fail) | Inside the ODD: as P2-5. Outside: the drop-off point is reported | Partly: 3 levels today. New: glare, flicker, out-of-ODD levels |
| **P2-10** Partly hidden and unusual | Hands partly under the arm, behind a rack, holding a tube or a tool, gloves of untested colours, a second person, sleeves only | Targeted pictures for each; the arm-only case counted apart (a known limit) | As P2-5 for hands in the ODD; for new objects the result is reported and any miss is a finding for the risk assessment | Partly: partly hidden 30 pictures today. New: quotas and new objects |
| **P2-11** Small changes that should not matter | Brightness ±10%, sensor noise ×2, 1-pixel shift, JPEG-like compression | Metamorphic test: the zone decision should not change. Count changes on 1,000 pictures | *(proposed)* Decision changes to a less serious zone in at most 0.5% of pictures (upper bound) | **New work** |
| **P2-12** Camera position | The camera bumped: 1° and 2° tilt, 1 cm shift, without recalibration | Render with the moved camera; the fixed rule keeps the old calibration | Report the drop; any miss rate over target means the file must require a calibration check (for example a start-up target check) | **New work** |
| **P2-13** Depth faults | Missing depth in the hand's box, extra depth noise (×3), a depth offset | `box_zone`'s worst-case fallback must apply when depth is missing | No missed stop-zone hand from missing depth (fallback applied every time) | Partly: fallback exists; new test pictures |
| **P2-14** Camera and detector faults | Missing, late (200 ms), frozen, repeated frames; dead camera; detector crash, nonsense output, too slow | Unit tests (`tests/test_guard.py`: camera and detector faults, start-up with a dead camera). New: inject each fault at **20 random moments in each of v3's Steps 1 to 5** of real jobs with a person near (100 per fault type) | The arm holds within 150 ms + the stop ramp every time, and restarts only after 1 s of good frames | **Unit tests run today.** New: in-job injection (a `--fault` option for `run_guarded.py`) |
| **P2-15** Uncertainty | The model near its threshold | Distribution of YOLO scores for hands in a zone and for clear pictures; how many stop-zone hands sit within ×2 of the threshold (0.05) | Reported; the margin goes into the file | Partly: scores are logged. New: the analysis |

---

## 7. Package 3: verification of Annex III 1.1.9 and 1.2.1

**Basis:** Annex III 1.1.9 and 1.2.1; Annex VII on changes to an approved type; ISO 13849-1 clause 10 and
13849-2 for fault lists; ISO/TS 15066 5.5.4 for the separation rule.
**Output:** a verification report with pass or fail against each criterion below.

Where a test injects events into real jobs, it uses **20 injections per v3 step (Steps 1 to 5) per event type**
unless stated otherwise: 100 per type, which shows a failure rate below 3% if all pass. That is enough to show
the mechanism works in every phase of the job. The PL itself is argued from the architecture (section 4.5).

### 7.1 Limits and correction (1.2.1, self-evolving part, (a) and (c))

| ID | Requirement | What we test, how | Pass | Evidence | Status |
|---|---|---|---|---|---|
| **P3-1** Task and movement space | Self-evolving (a): "shall not cause the machinery … to perform actions beyond its defined task and movement space" | (a) Commands that are too fast (each joint, the gripper) and that leave the gripper's or the elbow's box, injected into real jobs (20 per step per type). (b) A **fuzzing detector**: for whole jobs, the detector answers at random (any zone, any score, including invalid answers), to check that no ML output can make the robot faster or move it outside the box. (c) The 20 v3 jobs with nobody there: no false trip | (a) Every injection latched a stop; largest overshoot beyond the box and speed limit recorded and within the stop allowance. (b) Measured speed never above the limit × 1.25, the normal layer always active. (c) No trip in 20 jobs | Per-injection table, largest overshoot, logs | **Unit tests run today** (`test_too_fast_command_is_stopped`, `test_tool_speed_limit`, `test_leaving_the_work_area_is_stopped`, `test_each_joint_has_its_own_limit`, `test_the_elbow_has_its_own_box`, `test_measured_overspeed_latches_a_stop`); (c) **ran** (`results/nobody_perfect_20/`). New: (a) in-job injection, (b) fuzzing detector |
| **P3-2** Correction at any time | Self-evolving (c); particular attention (d), (f): stops work in every mode while the ML is active | The emergency stop at 20 random moments per step, also while the arm is slowed, held by the ML, and during a watchdog fault | Stop latched every time; arm standing still within the stop time stated in the file; stays stopped until reset; reset does not restart a stopped motion on its own | Stop times, logs | **Unit test runs today** (`test_emergency_stop`). New: in-job injection |
| **P3-3** Roll back a bad model | A bad model can be replaced by the last safe one | Registry `rollback` from v4 to v2, then a closed-loop job with the rolled-back model and a person; then re-activate v4 | The rolled-back version loads, its approved settings apply, the log records the change, the job matches v2's results | Registry history, logs, run table | **Unit tests run today** (`test_update_and_rollback`, `test_rollback_needs_an_earlier_version`). New: the end-to-end run |

### 7.2 Logs (1.2.1, general (f) and self-evolving (b))

| ID | Requirement | What we test, how | Pass | Evidence | Status |
|---|---|---|---|---|---|
| **P3-4** Safety-related decisions recorded, kept one year | Self-evolving (b): data on the safety-related decision-making process recorded and "retained for one year after its collection" | (a) **Rebuild:** `guard.replay` on every log of every run in Packages 2 and 3. (b) **Tamper:** edit, delete, insert, cut short, recompute hashes without the key. (c) **Retention design:** log size per hour of operation (10 decisions a second, with hand boxes) and the storage, rotation and export design for one year; an authority's request can be answered from an export | (a) Every decision rebuilt, no mismatch. (b) Every change detected. (c) The file states storage for a year of operation and an export procedure; we test the export on a long run | Replay reports, tamper results, size estimate | (a), (b) **run today** (replay in every run; `tests/test_safety_log.py`). (c) **New work**: no retention or export design exists yet (gap) |
| **P3-5** Software version tracing, five years | General (f): the tracing log of interventions and of safety software versions uploaded after sale, "enabled for five years after such upload" | A sequence of approve, activate, revoke, rollback and a refused upload. Check that the trace is complete, signed, survives a restart, and says when and by whom | Every event in the trace, verifiable with the key; retention of five years designed | Registry history, log extracts | Partly: the registry keeps the order of activations and logs loads and refusals. Gap: no "who", no retention design, the history lives in the registry file only |

### 7.3 Faults, starts and settings (1.2.1 general (a) to (e) and "particular attention" (a) to (g))

| ID | Requirement | What we test, how | Pass | Evidence | Status |
|---|---|---|---|---|---|
| **P3-6** Faults don't lead to hazards | General (a) to (c), (e); particular attention (g): faults and logic errors must not lead to a hazard; protective devices stay effective or give a stop command | The camera and detector faults of P2-14, injected in jobs with a person near. Also: the detector process killed, the GPU unavailable (the detector falls back or fails, and the watchdog holds) | The arm holds every time, within 150 ms + the stop ramp; no contact while moving | Fault table, logs | Unit tests **run today**. New: in-job injection |
| **P3-7** ML failure cannot disable the other safety functions | The ML is separate from the conventional safety functions | (a) The detector crashing on every frame while a command is too fast: the normal layer still stops it. (b) Code review: what the guard and the ML share (process, memory, clock), and what a crash of each does. (c) The floor scanner keeps reduced speed whatever the detector answers | (a) Stop every time. (b) Shared parts listed; any shared part whose failure disables a non-ML function is a finding (known: same process, section 3.3). (c) Reduced speed held in every case | Test output, review notes | (a) **Unit test runs today** (`test_normal_layer_works_when_the_detector_is_broken`). (b), (c) **New work** |
| **P3-8** No unexpected start | Particular attention (a): "shall not start unexpectedly" | (a) A hand already in the cell when the job starts (20 starts). (b) Restart after a hold: only after 1 s with no hand. (c) The emergency stop's reset does not start motion on its own | (a) The arm never moves. (b) No restart while a hand is inside S. (c) No motion until the program is restarted | Logs | (a) **Unit test runs today** (`test_start_up_check_holds_a_hand_already_there`); (b) in every run. New: (a) in jobs, (c). Whether automatic restart is allowed: question 7 |
| **P3-9** Parameters don't change uncontrolled | General (d); particular attention (b), (c): no uncontrolled change of parameters, settings or rules | Edit the threshold or picture size in the registry; swap model bytes; edit `ssm.settings()` values | Registry edits and swapped bytes refused and logged. Separation settings: protected and fingerprinted like the model, or a finding | Test output | Registry: **unit tests run today** (`test_signed_registry_refuses_hand_edits`, `test_load_passes_the_approved_settings`). SSM settings are logged per run but **not signed** (gap to check) |

### 7.4 Protection against corruption (1.1.9)

| ID | Requirement | What we test, how | Pass | Evidence | Status |
|---|---|---|---|---|---|
| **P3-10** Identify the safety software | The machine identifies the safety software installed and shows it at all times | `registry.py show`: versions, fingerprints, active version. Check that the fixed code (guard, rule, SSM) is identified too, by commit and fingerprint, in every run's results | Every safety-relevant file identified; the identification readable without tools beyond the machine's own | Output, run headers | Model: **runs today**. Code: **new work** (record commit and file fingerprints in run results) |
| **P3-11** Protect safety software and data, collect evidence of interventions | Critical software and data protected; legitimate and illegitimate interventions recorded | Load an unregistered model; a registered name with changed bytes; a revoked model; a hand-edited registry; a log edited with the hashes recomputed without the key | Each refused and logged | Test output, log extracts | **Unit tests run today** (`tests/test_registry.py`, `tests/test_safety_log.py`). Gaps for the file: the key is a plain file on disk; the camera's link and the hardware are not protected in simulation (IEC 62443-4-2 review on the specimen) |

### 7.5 The separation rule (ISO/TS 15066 5.5.4, ISO 10218-2:2025, ISO 13855)

| ID | What we test, how | Pass | Status |
|---|---|---|---|
| **P3-12** Separation distance | (a) S computed from the stated terms (`ssm.py`; `tests/test_ssm.py`). (b) Every stop's measured time ≤ T_s, and every hand-inside-S → standing still ≤ T_r + T_s, over all P2-7 runs. (c) The robot's outline covers every arm shape (50 random poses, a test) and the held tube. (d) Person speeds cover ISO 13855's 2.0 m/s for a hand and 1.6 m/s walking | All hold in every case | (a) to (c) **run today** (perfect detector: longest stop 0.33 s against 0.35 s allowed). (d) the person's reach speeds go up to 2.0 m/s already |
| **P3-13** Floor scanner timing | 0.1 s detection + 0.4 s ramp-down < 0.625 s walk-up time (`tests/test_ssm.py`). New cases: someone already standing in the strip at start; someone leaning in from beside the strip; walking speed 1.6 m/s from every side the scanner covers | Reduced speed established before the hand can start, in every case; cases the scanner cannot see go into the risk assessment | Timing **runs today**. New: the extra walk-up cases |

---

## 8. What we can run today, and what needs new work

### Runs today with existing scripts

| Script | Tests | Command (from `v3-safety-demo/`, 2 workers at most) |
|---|---|---|
| `evaluate.py` | P2-5 (on the current test set), condition breakdown for P2-3 | `pixi run python evaluate.py --weights runs/v4/weights/best.pt --name v4` |
| `nobody_scan.py` | P2-6 | `pixi run python nobody_scan.py --version v4 --jobs 4 5 6 7 --name test_v4` |
| `release_check.py` | P2-8 rules 1 to 5 | `pixi run python release_check.py results/evaluation_v2.json results/evaluation_v4.json --nobody results/nobody_test_v2.json results/nobody_test_v4.json` |
| `run_guarded.py` | P2-7, P3-1(c), P3-4(a), P3-12(b) | `pixi run python run_guarded.py --hand person --detector yolo --seeds 4 5 6 7 --workers 2` (about 25 min) |
| `compare_runs.py` | P2-7 table, P3-12(b) | `pixi run python compare_runs.py person_perfect_scanner person_yolo_v4_scanner` |
| `pytest tests` | P2-14, P3-1 to P3-3, P3-6 to P3-9, P3-11, P3-12 at unit level (92 tests) | `pixi run python -m pytest tests` (under a minute) |
| `registry.py show` | P3-10 (model part) | `pixi run python registry.py models/registry.json show` |

### New work

| # | What | For | Size |
|---|---|---|---|
| 1 | Data manifests with fingerprints, recorded with each model | P2-1, P1-5 | small script |
| 2 | Sealed test set from seeds 8 to 19, with condition quotas | P2-2, P2-3, P2-5, P2-6 | existing scripts plus quotas; about 30 min recording, rendering to be timed |
| 3 | Label review of 200 pictures | P2-4 | half a day by hand |
| 4 | Job-cluster bootstrap in `evaluate.py`; separation-violation count in `compare_runs.py` | P2-5, P2-7 | small |
| 5 | Closed-loop campaign to ≥ 299 reaches inside S | P2-7, P3-12 | about 20 jobs, roughly 2 hours at 2 workers |
| 6 | Paired exact test in `release_check.py` | P2-8 | small |
| 7 | Robustness renderings: glare, flicker, camera moved, depth faults, small changes, new objects | P2-9 to P2-13 | medium |
| 8 | Fault and event injection in real jobs (`--fault`, `--inject`, `--estop` options) | P2-14, P3-1, P3-2, P3-6, P3-8 | medium |
| 9 | Fuzzing detector | P3-1(b) | small |
| 10 | Commit and file fingerprints in every run's results; sign the SSM settings | P3-9, P3-10 | small |
| 11 | Log retention and export design; "who" in the version trace | P3-4(c), P3-5 | design note plus small code |
| 12 | The manufacturer file (plan.md section 4.5) | P1-2 to P1-4, P1-7 | about a day |

Each campaign over about 10 minutes is announced before it starts, with its expected time.

---

## 9. Not tested here: needs the real machine

| What | Why it matters | What the specimen test would be |
|---|---|---|
| Real camera images (light, glare, real gloves and skin, motion blur) | The detector learned from rendered shapes; real hands look different | A set of real recordings at the manufacturer's bench, labelled, measured as P2-5; the closed loop with a test body |
| Real stopping time and distance of the UR5e | T_s in S comes from the simulated stop | Stop measurements per ISO 13855 (the highest of 10, at full and reduced speed, with load) |
| Real floor scanner | Ideal in simulation | A certified IEC 61496-3 Type 3 scanner, its response time and field set-up checked on site |
| Contact force | Not modelled | Only if the file relies on power and force limiting too |
| Cybersecurity of the hardware and network | 1.1.9's hardware part | IEC 62443-4-2 review, physical access to the camera link |
| Real computing hardware and timing | Detector time per frame, GPU faults | Timing and fault tests on the target computer |

The report lists these as "not tested: needs the real machine".

---

## 10. Open questions for the notified body

1. **Self-evolving.** Our model is trained before sale and does not learn in use; new versions come only
   through a signed registry. Do you treat it as "fully or partially self-evolving behaviour" under Annex I
   Part A items 5 and 6? Recital 55 excludes only "software incapable of learning or evolving", and the
   Commission's guide chapter on this was rejected in October 2026. If not, we read the system as Annex I Part B
   item 15 ("Protective devices designed to detect the presence of persons"), where self-assessment needs
   harmonised standards covering all relevant requirements (Article 25(3)). None exist for ML, so a notified body
   would still be needed. Do you agree?
2. **Which 1.2.1 paragraphs apply.** If the model is not self-evolving, do the one-year decision log and the
   "task and movement space" paragraph still apply to it? We test them either way.
3. **Classification under ISO/IEC TR 5469 clause 6.** Do you agree with our reading of the AI technology class
   and usage level for a detector whose output only feeds a fixed rule, with non-ML supervision around it?
4. **Credit for the ML channel.** Must the required PL (normally PL d for SSM) be reached without crediting the
   ML, with the ML only adding protection? Or do you accept a statistical argument for the ML channel, and on
   what basis, given that IEC 61508-3 marks AI as not recommended from SIL 2?
5. **Pass criteria.** No standard sets ML performance numbers. Do you accept the proposed targets (missed
   stop-zone hands ≤ 1% per picture at 95%; zero reach-level failures in at least 299 closed-loop reaches), or do
   you set others? Is the reach (not the picture) the right unit for the safety claim?
6. **Simulation evidence.** What share of the evidence may come from simulation, and how many specimen trials
   do you need to accept that the simulation's results carry over (a correlation check)?
7. **Automatic restart.** Do you accept the arm restarting on its own 1 s after the separation is restored, as
   ISO 10218-2:2025 allows for SSM, or do you require an operator's action?
8. **Updates.** Which model changes need an addition to the certificate under Annex VII: a retrain on more data,
   a new threshold, a new architecture? Is a fixed update test (P2-8 and P2-7 on a fresh sealed set) enough for a
   retrain, with a report to you, or do you retest each one?
9. **Method documents.** While no harmonised standard covers ML, do you accept ISO/IEC TR 5469 (and later
   ISO/IEC TS 22440) as the method basis, with ISO/IEC TS 4213 for the metrics? Until the delegated acts under
   the Digital Omnibus apply (by 2 August 2028), do you also want evidence against AI Act Articles 10, 12 and 15?
10. **Logs.** For the one-year decision log, is recording the zone, the score, the hand boxes and the action
    enough, or do you expect the camera pictures as well (with the privacy issues that brings)?
11. **Our qualification.** Do you require ISO/IEC 17025 accreditation for this test scope, or accept our work
    under your quality system?
12. **Other requirements.** Do you assess 1.1.6 (communicating planned actions) and 1.3.7 (contact risks) for
    this function, and do you want evidence on them from us?

---

## 11. Sources

Regulations and EU documents:

- Regulation (EU) 2023/1230 on machinery: <http://data.europa.eu/eli/reg/2023/1230/oj> (EUR-Lex:
  <https://eur-lex.europa.eu/eli/reg/2023/1230/oj>). Recitals 54, 55; Articles 25(2), (3), 32; Annex I Part A
  items 5, 6, Part B item 15; Annex II items 2, 18, 19; Annex III General principles 1, 1.1.9, 1.2.1, 1.3.7;
  Annex IV Part A (b), (e), (f), (g), (m), (n); Annex VII 7.2
- Regulation (EU) 2024/1689 (AI Act): <http://data.europa.eu/eli/reg/2024/1689/oj> (Article 6(1), Annex I;
  Articles 9, 10, 12, 15)
- Regulation (EU) 2026/1744 (Digital Omnibus on AI): <http://data.europa.eu/eli/reg/2026/1744/oj> (amended
  AI Act Article 2(2), Article 113, Annex I; amended Machinery Regulation Articles 8 and 20)
- Status of harmonised standards under the Machinery Regulation: [IBF Solutions, 21 Oct 2026](https://www.ibf-solutions.com/en/seminars-and-news/news/new-machinery-regulation-status-of-harmonised-standards)

Guidance and practice (section 2.3):

- Commission machinery page (guide status): <https://single-market-economy.ec.europa.eu/sectors/mechanical-engineering/machinery_en>
- Guide, temporary and partial publication (Nov 2026): <https://webgate.ec.europa.eu/circabc-ewpp/d/d/workspace/SpacesStore/166b0ff4-dae4-4029-8a09-793ebd55cddb/download>
- Editorial Group report to the Machinery Expert Group, 22 Oct 2026, slide 4 (third-party copy):
  <https://www.ibf-solutions.com/fileadmin/dateidownloads/mr-editorial-group-report-to_meg-2026-1022.pdf>
- Standardisation request C(2025) 129 (third-party copy): <https://www.ibf-solutions.com/fileadmin/dateidownloads/standardisation-request-mr.pdf>
- CNB/M Recommendations for Use, 28 Nov 2025 (CNB/M/00.513 and 00.514 Rev 02; third-party compilation):
  <https://www.ibf-solutions.com/fileadmin/dateidownloads/horizontal-recommendations-for-use-rfus-mr-05-2026.pdf>
- DGUV Test, AI in products: <https://www.dguv.de/dguv-test/prod-pruef-zert/konform-prod/kuenstliche-intelligenz-ki/index.jsp>
- TÜV AUSTRIA, JKU, SCCH, "Safe and Certifiable AI Systems" (sections 4.1, 5.1.2, 5.1.3, 6.2): <https://arxiv.org/html/2509.08852v1>
- EASA AI Concept Paper Issue 02 (p. 21, p. 67; DM-01, LM-13, LM-14, CM-01): <https://www.easa.europa.eu/en/downloads/139504/en>
- Fraunhofer IKS, dependable person detection: <https://www.iks.fraunhofer.de/content/dam/iks/documents/whitepaper-dependable-person-detection.pdf>
- TÜV Rheinland and NVIDIA Halos, June 2026: <https://www.tuv.com/press/en/press-releases/tuv-rheinland-supports-nvidia-halos-for-robotics.html>
- ISO/IEC TS 22440 direction: [A3, automate.org](https://www.automate.org/ai/news/ai-and-functional-safety-understanding-iso-iec-ts-22440)

Standards (catalogue pages; the texts are paid):

- ISO/IEC TR 5469:2024: <https://www.iso.org/standard/81283.html>; contents read from the
  [published preview](https://cdn.standards.iteh.ai/samples/81283/a480bab0b69c4335986c2b0de971308d/ISO-IEC-TR-5469-2024.pdf)
- ISO/IEC TS 22440-1 (draft): <https://www.iso.org/standard/89535.html>
- ISO 13849-1:2023: <https://www.iso.org/standard/73481.html>; ISO 13849-2:2012: <https://www.iso.org/standard/53640.html>;
  changes in the 2023 edition: [Pilz](https://www.pilz.com/en-INT/support/law-standards-norms/functional-safety/en-iso-13849-1/index.html)
- IEC 62061:2021+A1:2024: <https://webstore.iec.ch/en/publication/93654>
- IEC 61508-3:2010: <https://webstore.iec.ch/publication/5517>
- ISO 10218-2:2025: <https://www.iso.org/standard/73934.html>; ISO/TS 15066:2016: <https://www.iso.org/standard/62996.html>
- ISO 13855:2024: <https://www.iso.org/standard/80590.html>; K values and the 2024 changes: [Pilz](https://www.pilz.com/en-BE/support/law-standards-norms/iso-standards/efficiency-guards/en-iso-13855)
- IEC 61496-3:2018: <https://webstore.iec.ch/en/publication/27378>; IEC TS 61496-4-3:2022: <https://webstore.iec.ch/publication/63436>
- ISO/IEC TS 4213:2022: <https://www.iso.org/standard/79799.html>
- ISO/IEC 42001:2023: <https://www.iso.org/standard/81230.html>
- IEC 62443-4-2: <https://webstore.iec.ch/publication/34421>

Our own documents: [plan.md](plan.md), [detector.md](detector.md), [detector-results.md](detector-results.md),
[safety-layer.md](safety-layer.md), [integration.md](integration.md), [separation.md](separation.md); the
offering page content in dodao-ui PR #1923 (`dodao-home/src/components/ml-safety-evaluation/mlEvaluationContent.ts`).
