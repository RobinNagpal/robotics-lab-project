# Keeping and handing over the logs

Design note for test plan items P3-4(c) and P3-5 (new work item 11), 4 December. Code: `safety_log.py`
(`export`, `expired`) and `registry.py` (the signed `trace`).

## What the rules ask

The Machinery Regulation (Annex III 1.2.1) asks for two records, kept for different times:

| Record | What it holds | Kept for | Where it lives here |
|---|---|---|---|
| **Safety decisions** | every decision of the safety layer: time, frame, model version, score, zone, action, reason, hand boxes | **1 year** after collection | the safety log: one file per job, `results/<run>/log_seedNN.jsonl` |
| **Version trace** | which safety software versions were approved, activated, revoked or rolled back, refused attempts, **who** did it and **when** | **5 years** after each upload | the model registry's signed `trace` (`models/registry.json`); loads and refusals also go into each safety log |

Words used here:

- **Chain**: each log entry carries the hash of the entry before it, signed with the secret key (HMAC). A
  changed, deleted or added entry breaks the chain.
- **Head**: the last entry's hash. It is kept apart from the log (in the run's `results.json`, `log_head`),
  so a log with its end cut off is caught too.
- **Export**: a copy of a log in a file anyone can read (JSON, or CSV for a spreadsheet), with the result of
  the chain check written next to it.

## How big the logs get

Measured on the sealed closed-loop runs (`sealed_person_v5_r1`, a person reaching in, YOLO v5): **343 bytes
per entry, 10 entries a second, 12.5 MB per hour of operation**. About one entry in five carries hand boxes.
With a hand in view all the time it is about 15 MB per hour. The logs compress five times (gzip).

| Operation | Hours a year | Raw | Compressed |
|---|---|---|---|
| Two shifts, 250 days | 4,000 | 50 GB | 10 GB |
| Around the clock | 8,760 | 110 GB | 22 GB |

One year of decisions fits easily on the controller's own disk, or on a small industrial PC beside it.

## The design

1. **Write.** The guard writes each decision as it makes it, one line each, flushed at once (as now). On the
   machine, one file per shift (here: one per job).
2. **Close.** At the end of a file, its head goes to a second place the log writer cannot rewrite (here: the
   run's `results.json`; on the machine: the controller's secure store, beside the key).
3. **Compress and copy.** A closed file is compressed and copied once a day to a second store that can only
   be added to (write-once storage or a backup server). The copy keeps its head with it.
4. **Delete after the keeping time.** `safety_log.py expired <folder> --days 365` lists the files whose last
   entry is over a year old. They are deleted after an export if anyone wants one, and the deletion itself
   is logged. Nothing is deleted on its own.
5. **Answer a request.** For an authority (or the notified body), export the logs asked for:

   ```
   pixi run python safety_log.py export results/<run>/log_seed04.jsonl out.json --head <log_head>
   pixi run python safety_log.py export results/<run>/log_seed04.jsonl out.csv     # plus out.check.json
   ```

   The export says which file it came from (its SHA-256), how many entries, whether it was checked with the
   key and against the head kept apart, and any problem found. The entries in a JSON export still carry
   their chain, so the check can be repeated on the export itself.

**The version trace** is small (one line per action). It lives in the signed registry, so it cannot be edited
without the key, and it survives a restart. Every action records who and when; refused actions are recorded
too. `registry.py <registry> trace` prints it. Nothing is trimmed on its own: `Registry.trace_older_than(days)`
lists entries past five years, and removing them would need the key and would itself be recorded. We suggest
keeping it for the machine's whole life.

**Who.** The operator's name comes from `--by` on the command line, else the `SAFETY_OPERATOR` environment
variable, else the computer's login name. A registry written before the trace existed still loads; its first
change starts the trace with a note of the earlier activations, which have no who or when.

## Limits (for the technical file)

- **The name is not checked.** Anyone can type any name. On the machine, actions on the registry should need
  a login on the controller (its user accounts), and the name should come from that login.
- **Simulation time, not clock time.** Log entries carry the simulation's time. A file's age is therefore
  taken from its last write on disk, which copying a file can change. The machine should stamp each entry
  with the controller's clock, as an `at` field (UTC); `expired` already uses it when it is there. The
  registry's trace has clock times already.
- **The key is a plain file** (`keys/safety.key`, known gap from P3-11). Whoever can read it can rewrite the
  chain. On the machine it belongs in the controller's secure storage.
- **Not yet tried on a long run.** P3-4(c) asks for the export to be tested on a long log. The unit tests
  (`tests/test_safety_log.py`) cover export, change detection and the expiry list; a long-run export is one
  command on any finished run (above).
