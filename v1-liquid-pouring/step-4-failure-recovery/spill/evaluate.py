"""Score the spill network on the test pours (scenes it never saw): every picture, and every pour as the boss
would use it.

    python -m spill.evaluate [--name first] [--split test]

Per picture: how far the count is from the truth. Per pour, live as in the session (a picture every 0.25 s,
the last 3 pictures' middle value, rounded):

    new this pour   the count now minus the count before the pour began (balls already in the tray from an
                    earlier spill are not new): 3 already there and 7 now is 4 new
    big spill       new balls over 2 % of the tube (3 balls medium, 4 large): does the network say so in the
                    same pours as the truth, and how much later
    false alarm     a pour with no new balls where the network ever says 1 or more new
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .data import Pours
from .net import SpillNet
from .train import OUT, device, predict

LIMIT = {"size150": 3, "size200": 4}  # balls: 2 % of a medium or large tube


def live(series: np.ndarray) -> np.ndarray:
    """The boss's reading: the middle of the last 3 pictures, rounded."""
    out = np.empty_like(series)
    for i in range(len(series)):
        out[i] = np.median(series[max(0, i - 2) : i + 1])
    return np.round(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--name", default="first", help="the training run (a subfolder of runs/spill)")
    args = parser.parse_args()
    dev = device()
    data = Pours(args.split)
    net = SpillNet().to(dev)
    run = OUT / args.name
    net.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    pred = predict(net, data, dev)
    truth = data.count
    err = np.abs(pred - truth)
    exact = np.round(pred) == truth
    per_picture = {
        "pictures": len(truth),
        "mean_error_balls": round(float(err.mean()), 3),
        "exact_share": round(float(exact.mean()), 3),
        "within_1_share": round(float((np.abs(np.round(pred) - truth) <= 1).mean()), 3),
        "hidden_share": round(float(1 - data.visible.sum() / max(1, truth.sum())), 3),
    }
    buckets = {
        "0": truth == 0,
        "1-3": (truth >= 1) & (truth <= 3),
        "4-7": (truth >= 4) & (truth <= 7),
        "8+": truth >= 8,
    }
    per_picture["by_count"] = {
        k: dict(
            pictures=int(b.sum()),
            mean_error=round(float(err[b].mean()), 3),
            exact=round(float(exact[b].mean()), 3),
        )
        for k, b in buckets.items()
        if b.any()
    }
    pours = []
    for k, meta in enumerate(data.meta):
        i = data.pour == k
        p, t = live(pred[i]), truth[i]
        new_p, new_t = p - p[0], t - t[0]
        limit = LIMIT[meta["start"].split("_")[1]]
        big_t = np.flatnonzero(new_t > limit)
        big_p = np.flatnonzero(new_p > limit)
        pours.append(
            dict(
                name=meta["name"],
                fault=(meta["fault"] or {}).get("kind", "none"),
                colour=meta["colour"],
                already=int(t[0]),
                already_read=int(p[0]),
                new_true=int(new_t[-1]),
                new_read=int(new_p[-1]),
                big_true=bool(len(big_t)),
                big_read=bool(len(big_p)),
                big_late_s=round(float(data.time[i][big_p[0]] - data.time[i][big_t[0]]), 2)
                if len(big_t) and len(big_p)
                else None,
                false_alarm=bool(new_t.max() == 0 and new_p.max() >= 1),
                worst_error=int(np.abs(p - t).max()),
            )
        )
    summary = {
        "per_picture": per_picture,
        "pours": len(pours),
        "new_exact": sum(p["new_read"] == p["new_true"] for p in pours),
        "big_spill_right": sum(p["big_read"] == p["big_true"] for p in pours),
        "big_spills": sum(p["big_true"] for p in pours),
        "false_alarms": sum(p["false_alarm"] for p in pours),
        "no_spill_pours": sum(p["new_true"] == 0 for p in pours),
    }
    out = run / f"evaluate_{args.split}.json"
    out.write_text(json.dumps(dict(summary=summary, pours=pours), indent=1))
    print(json.dumps(summary, indent=1))
    print(
        "\n| pour | spill made | ball colour | already in tray (true / read) | new (true / read) "
        "| big spill (true / read) |"
    )
    print("|---|---|---|---|---|---|")
    for p in pours:
        print(
            f"| {p['name']} | {p['fault']} | {p['colour']} | {p['already']} / {p['already_read']} | "
            f"{p['new_true']} / {p['new_read']} | {p['big_true']} / {p['big_read']} |"
        )


if __name__ == "__main__":
    main()
