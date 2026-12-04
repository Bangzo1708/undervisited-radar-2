"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of Roblox game records from /input/<id>.in and writes a
ranked shortlist of at most 10 eligible game ids to /output/<id>.out.

Approach (designed from the 12 public practice snapshots):

1.  Spike-proof growth estimate.  For each game we fit the daily growth rate
    on the *log* of its nonzero daily visits with a Theil-Sen slope (the
    median of all pairwise slopes).  A one-day spike only touches a few
    pairs, so it cannot lift the estimate the way a least-squares fit or a
    last-day ranking would; a game that climbs steadily for two weeks gets
    a genuinely positive slope.  The fitted level at the last day and the
    slope project the next 30 days of visits with the growth rate gently
    decaying, and the projection is added to the visits the game already
    has.  Games are ranked by that projected 30-day total.

2.  Short histories are shrunk, not trusted.  A slope fitted from only a
    few nonzero days is noisy, so it is pulled toward zero in proportion
    to how little history there is, and the fitted level is recomputed
    from the shrunk slope.  A game with two nonzero days gets a heavily
    discounted two-point slope; a game with a single day of history gets
    no slope at all, only a modest quality-driven growth guess.

3.  Staying power adjusts the slope.  The share of visits that became
    favorites and the average session length are noisy signs of whether
    growth will last, so they scale the fitted slope up or down by up to
    about a third around the middle of their ranges.

4.  The week sets the rules.  A "heat" index for the whole snapshot --
    the median growth slope of the well-observed eligible games, the
    share of them growing fast, and the drift of the established games
    (25k visits or more) -- tells a viral week from a quiet one and both
    from a week where nothing breaks out.  In a cold week (heat below
    -1) nothing is strong enough to trust, so the answer is the empty
    list, which is the only passing answer there.  In a hot week the
    growth cap and the persistence are raised and the list is filled to
    10 picks, because with 11+ breakouts extra picks cost nothing in the
    denominator.  In a quiet week the list is kept short (at most 4),
    because with only 2-4 breakouts every extra wrong pick dilutes the
    score.

Only the standard library is used.  The program is fully deterministic:
no randomness, no clock, no network, and ties are broken by game id.
"""

import json
import math
import os
import statistics
import sys

GATE = 95000.0          # projected 30-day total a pick must clear
COLD_HEAT = -1.0        # below this heat the answer is always empty
VIRAL_HEAT = 2.5        # at/above this heat the week is viral
MID_HEAT = 0.5          # at/above this heat the week is normal, else quiet
BREAKOUT_TOTAL = 100000
HORIZON_DAYS = 30


def clamp(value, low, high):
    return low if value < low else high if value > high else value


def theil_sen(xs, ys):
    """Median pairwise slope; robust to one or two outlying days."""
    slopes = []
    for a in range(len(xs)):
        for b in range(a + 1, len(xs)):
            slopes.append((ys[b] - ys[a]) / (xs[b] - xs[a]))
    slopes.sort()
    return slopes[len(slopes) // 2] if slopes else 0.0


def quality(game):
    """Staying-power score in [0, 1] from favorites share and session length."""
    visits = game.get("visits") or 0
    fav_share = (game.get("favorites") or 0) / visits if visits > 0 else 0.0
    session = game.get("avg_session_min") or 0.0
    fav_part = clamp((fav_share - 0.03) / 0.06, 0.0, 1.0)
    sess_part = clamp((session - 10.0) / 12.0, 0.0, 1.0)
    return 0.5 * sess_part + 0.5 * fav_part


def week_heat(games):
    """Heat index of the snapshot: platform-wide growth, not one game.

    Median Theil-Sen log slope over eligible games with at least 7
    nonzero days, the share of them growing faster than 0.05/day, and
    the second-half / first-half drift of the established games.
    """
    eligible = [g for g in games if (g.get("visits") or 0) < 25000]
    established = [g for g in games if (g.get("visits") or 0) >= 25000]
    slopes = []
    for game in eligible:
        days = game.get("daily_visits") or []
        nz = [(i, v) for i, v in enumerate(days) if v > 0]
        if len(nz) >= 7:
            xs = [i for i, _ in nz]
            ys = [math.log(v) for _, v in nz]
            slopes.append(theil_sen(xs, ys))
    if slopes:
        median_slope = statistics.median(slopes)
        fast_share = sum(1 for s in slopes if s > 0.05) / len(slopes)
    else:
        median_slope = 0.0
        fast_share = 0.0
    drift = 1.0
    if established:
        first = 0
        second = 0
        for game in established:
            days = game.get("daily_visits") or []
            half = len(days) // 2
            first += sum(days[:half])
            second += sum(days[half:])
        if first > 0:
            drift = second / first
    return 100.0 * median_slope + 2.0 * fast_share + (drift - 1.0)


def project_total(game, heat):
    """Projected visits 30 days after the snapshot for one game."""
    visits = game.get("visits") or 0
    days = game.get("daily_visits") or []
    nz = [(i, v) for i, v in enumerate(days) if v > 0]
    q = quality(game)
    cap = clamp(0.16 + 0.015 * heat, 0.09, 0.20)
    decay = clamp(0.965 + 0.008 * heat, 0.96, 0.995)
    last_index = len(days) - 1 if days else 0

    if len(nz) >= 3:
        xs = [i for i, _ in nz]
        ys = [math.log(v) for _, v in nz]
        rate = theil_sen(xs, ys)
        rate = clamp(rate, -0.05, cap)
        rate = rate * (1.0 + 0.6 * (q - 0.5))
        rate = clamp(rate, -0.05, cap)
        if len(nz) < 14:
            rate = rate * (len(nz) / (len(nz) + 4.0))
        intercept = statistics.median([y - rate * x for x, y in zip(xs, ys)])
        level = math.exp(intercept + rate * last_index)
        total = float(visits)
        current = level
        for step in range(HORIZON_DAYS):
            total += current
            current *= 1.0 + rate * (decay ** step)
        return total

    if len(nz) == 2:
        (i1, v1), (i2, v2) = nz
        gap = max(1, i2 - i1)
        rate = math.log(v2 / v1) / gap if v1 > 0 and v2 > 0 else 0.0
        rate = clamp(rate, -0.05, cap) * 0.6
        rate = rate * (2.0 / (2.0 + 4.0))
        total = float(visits)
        current = float(v2)
        for _ in range(HORIZON_DAYS):
            total += current
            current *= 1.0 + rate
        return total

    if len(nz) == 1:
        level = float(nz[0][1])
        rate = 0.02 + 0.10 * q + 0.01 * max(0.0, heat)
        total = float(visits)
        current = level
        for _ in range(HORIZON_DAYS):
            total += current
            current *= 1.0 + rate
        return total

    return float(visits)


def rank_games(snapshot):
    games = snapshot.get("games") or []
    seen = set()
    eligible = []
    for game in games:
        gid = game.get("id")
        if not isinstance(gid, str) or gid in seen:
            continue
        seen.add(gid)
        if (game.get("visits") or 0) < 25000:
            eligible.append(game)

    heat = week_heat(games)
    if heat < COLD_HEAT:
        return []

    scored = []
    for game in eligible:
        scored.append((project_total(game, heat), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))

    if heat >= VIRAL_HEAT:
        picks = [gid for total, gid in scored if total >= GATE][:10]
        if len(picks) < 10:
            for _, gid in scored:
                if gid not in picks:
                    picks.append(gid)
                if len(picks) >= 10:
                    break
        return picks
    if heat >= MID_HEAT:
        return [gid for total, gid in scored if total >= GATE][:6]
    return [gid for total, gid in scored if total >= GATE][:4]


def resolve_paths(argv):
    """Work out the input/output files.

    Grader mode (no arguments): the single *.in file mounted under
    /input, answer written to /output/<same stem>.out.  With arguments
    the paths (or a bare case id) may be given explicitly, which is
    only used for local checks.
    """
    if len(argv) >= 2:
        first = argv[1]
        if first.endswith(".in") and os.path.isfile(first):
            in_path = first
        elif "/" not in first:
            in_path = os.path.join("/input", first + ".in")
        else:
            in_path = first
        if len(argv) >= 3:
            out_path = argv[2]
        else:
            stem = os.path.basename(in_path)
            if stem.endswith(".in"):
                stem = stem[:-3]
            out_path = os.path.join("/output", stem + ".out")
        return in_path, out_path
    in_dir = "/input"
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file under /input")
    stem = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join("/output", stem + ".out")


def main(argv):
    out_path = None
    try:
        in_path, out_path = resolve_paths(argv)
    except Exception:
        # No case file could be located. If the caller named an output
        # file explicitly, still leave a valid (empty) answer there
        # instead of crashing with no output at all.
        if len(argv) >= 3:
            out_path = argv[2]
        else:
            return
        in_path = None
    ranked = []
    try:
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as handle:
                snapshot = json.load(handle)
            ranked = rank_games(snapshot)
    except Exception:
        ranked = []
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main(sys.argv)
