import os
import json
import itertools
import argparse
import math
import requests

# ================================================================
# Movement & Utility Definitions
# ================================================================
DIRS = {
    "north": (-1, 0),
    "south": (1, 0),
    "west":  (0, -1),
    "east":  (0, 1),
}
DIR_NAMES = ["north", "east", "south", "west"]
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}


def go_tokens(plan_dirs):
    """Convert direction list -> GO actions."""
    return [f"GO {d}" for d in plan_dirs]


def load_config(env_filename):
    """
    Load agent config JSON from agent-configs/<env_filename>.
    """
    base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg_path = os.path.join(base_path, "agent-configs", env_filename)
    with open(cfg_path, "r") as f:
        return json.load(f)


def cell_at(rows, r, c):
    """
    Safe map access; anything outside the grid counts as meadow (M).
    rows: list of strings (map lines)
    """
    h, w = len(rows), len(rows[0])
    if 0 <= r < h and 0 <= c < w:
        return rows[r][c]
    return "M"


# ================================================================
# Physics Simulation (movement + timing)
# ================================================================
def simulate_plan_from(start_r, start_c, rows, plan_dirs, max_time):
    """
    Simulate following the plan from a given starting cell (start_r, start_c)
    on the given map (rows) up to max_time.

    Timing model (as implemented here):

    - Normal move on non-pit terrain:
        current != 'P'
        target not 'W' and not 'P'  => +1.0 h

    - Enter pit from non-pit:
        current != 'P', target == 'P'  => +0.5 h (half cell to pit boundary)

    - Move within pits:
        current == 'P', target == 'P'  => +0.5 h

    - Leave pit to water:
        current == 'P', target == 'W'  => +4.0 h and done (success if <= max_time)

    - Leave pit to non-water (M, B, C):
        current == 'P', target in {M,B,C}  => +4.5 h (4 climb + 0.5 to new center)

    - Enter water from non-pit:
        current != 'P', target == 'W'  => +0.5 h and done (success if <= max_time)
    """
    time = 0.0
    r, c = start_r, start_c

    for step in plan_dirs:
        dr, dc = DIRS[step]
        nr, nc = r + dr, c + dc

        current = cell_at(rows, r, c)
        target = cell_at(rows, nr, nc)

        if current == "P":
            # Pit behaviour
            if target == "P":
                # Move inside pit system
                time += 0.5
                r, c = nr, nc
            elif target == "W":
                # Climb out into water
                time += 4.0
                return (time <= max_time), time
            else:
                # Climb out into non-water (M/B/C)
                time += 4.5
                r, c = nr, nc
        else:
            # Non-pit behaviour
            if target == "W":
                # Enter cave entrance (water)
                time += 0.5
                return (time <= max_time), time
            elif target == "P":
                # Enter pit: half cell to boundary
                time += 0.5
                r, c = nr, nc
            else:
                # Normal full-cell move
                time += 1.0
                r, c = nr, nc

        if time > max_time:
            # Exceeded max-time: failure for this start cell
            return False, time

    # Plan ended without reaching a W
    return False, time


# ================================================================
# Observation Models (vision + echo)
# ================================================================
def obs_weight(cell_char, obs_char):
    """
    Vision observation weight.

    - B/C confusion:
      If observation is 'B', we treat true B with prob 0.8, true C with 0.2.
      If observation is 'C', we treat true C with prob 0.8, true B with 0.2.
    - All other cell types must match exactly.
    """
    if obs_char is None:
        return 1.0

    if obs_char == "B":
        return 0.8 if cell_char == "B" else (0.2 if cell_char == "C" else 0.0)
    if obs_char == "C":
        return 0.8 if cell_char == "C" else (0.2 if cell_char == "B" else 0.0)
    return 1.0 if cell_char == obs_char else 0.0


def echo_prob_true(rows, r, c):
    """
    P(echo=True | Wumpus at (r,c)):

    - If cell is a pit (P): 1.0
    - If there are no pits anywhere: 0.0
    - Otherwise: 1 / d^2 where d is Euclidean distance to nearest pit cell
                 (distance between cell centers).
    """
    h, w = len(rows), len(rows[0])
    any_pit = any("P" in row for row in rows)

    if rows[r][c] == "P":
        return 1.0
    if not any_pit:
        return 0.0

    best = float("inf")
    for rr in range(h):
        for cc in range(w):
            if rows[rr][cc] == "P":
                dx = rr - r
                dy = cc - c
                d = math.hypot(dx, dy)
                if d < best:
                    best = d

    d = best
    if d == 0.0:
        return 1.0
    return 1.0 / (d * d)


def echo_weight(rows, r, c, echo_obs):
    """
    Likelihood P(observed echo | Wumpus at (r,c)).

    echo_obs is a boolean (True/False) from the server.
    """
    if echo_obs is None:
        return 1.0

    p_true = echo_prob_true(rows, r, c)
    if echo_obs:
        return p_true
    else:
        return 1.0 - p_true


# ================================================================
# Posterior over starting cells
# ================================================================
def build_posterior(rows, percept):
    """
    Compute P(C = (r,c) | observations) once per request, and reuse it
    for all candidate plans.

    Returns:
      posterior: list of ((r,c), prob)
      max_time:  percept["max-time"]
    """
    max_time = percept["max-time"]
    obs = percept["observations"]
    cell_obs = obs.get("current-cell")
    echo_obs = obs.get("echo")

    raw_weights = []

    for r in range(len(rows)):
        for c in range(len(rows[0])):
            # vision
            w = obs_weight(rows[r][c], cell_obs)
            if w == 0.0:
                continue

            # echo
            if echo_obs is not None:
                w_echo = echo_weight(rows, r, c, echo_obs)
                if w_echo == 0.0:
                    continue
                w *= w_echo

            raw_weights.append(((r, c), w))

    if not raw_weights:
        # Very unlikely fallback: uniform over all cells
        cells = [((r, c), 1.0) for r in range(len(rows)) for c in range(len(rows[0]))]
        total = float(len(cells))
        posterior = [(rc, w / total) for rc, w in cells]
    else:
        total = sum(w for _, w in raw_weights)
        posterior = [(rc, w / total) for rc, w in raw_weights]

    return posterior, max_time


# ================================================================
# Success Chance & Expected Time
# ================================================================
def compute_success_and_time(rows, max_time, posterior, plan_dirs):
    """
    Given:
      - rows: map as list of strings
      - max_time: environment max-time
      - posterior: list of ((r,c), prob)
      - plan_dirs: list of directions, e.g. ["north", "east", ...]

    Compute:
      - success chance (sum of posterior mass where plan reaches W within max_time)
      - expected time conditional on success:
            E[T | success] = sum p(c)*t(c) / sum p(c)
            over successful starting cells c.
    """
    success_mass = 0.0
    weighted_time = 0.0

    for (r, c), p in posterior:
        success, t = simulate_plan_from(r, c, rows, plan_dirs, max_time)
        if success and t <= max_time:
            success_mass += p
            weighted_time += p * t

    sc = success_mass
    et = (weighted_time / success_mass) if success_mass > 0 else max_time
    return sc, et


def plan_rating(sc, et, max_time):
    """
    Rating function given by the assignment:

        rating = sc * et + (1 - sc) * max_time

    Lower is better.
    """
    return sc * et + (1.0 - sc) * max_time


# ================================================================
# Plan Search (small maps: exhaustive, big maps: beam search)
# ================================================================
def is_pruned_sequence(seq):
    """
    Simple pruning: if the sequence ends with an immediate backtrack
    (north,south) or (east,west), we discard it.
    """
    for i in range(1, len(seq)):
        if OPPOSITE.get(seq[i]) == seq[i - 1]:
            return True
    return False


def choose_max_len_small(max_time):
    """
    For env-1..4 (5x5 maps, small max-time): choose exhaustive search depth.
    """
    if max_time <= 2.1:
        return 4
    if max_time <= 6.1:
        return 6
    return 7


def exhaustive_search(rows, max_time, posterior):
    """
    Used for env-1..4 (5x5 maps). Enumerates all sequences up to max_len.
    """
    max_len = choose_max_len_small(max_time)
    best_plan = None
    best_sc = 0.0
    best_et = max_time
    best_rating = float("inf")

    for L in range(1, max_len + 1):
        for dirs in itertools.product(DIR_NAMES, repeat=L):
            if is_pruned_sequence(dirs):
                continue

            sc, et = compute_success_and_time(rows, max_time, posterior, dirs)
            r = plan_rating(sc, et, max_time)

            if (r < best_rating) or (
                r == best_rating and (sc > best_sc or (sc == best_sc and et < best_et))
            ):
                best_plan = list(dirs)
                best_sc = sc
                best_et = et
                best_rating = r

    return best_plan, best_sc, best_et, best_rating


def choose_beam_params(rows, max_time):
    """
    Adaptive beam search parameters for larger maps.

    - For small maps (<=5x5) we don't actually use this (exhaustive search),
      but keep a safe default anyway.
    - For larger maps, scale the max depth with both map size and max_time,
      and keep a moderate beam width.
    """
    h, w = len(rows), len(rows[0])

    # Shouldn't be used for env-1..4, but keep something reasonable:
    if h <= 5 and w <= 5:
        return 6, 80

    # General rule for unknown future environments:
    # - Depth bounded by max_time (you can't meaningfully do more steps than time)
    # - Also bounded by map diameter (h + w) to avoid crazy long paths
    max_depth = min(int(max_time), h + w)

    # Beam width: trade-off between quality and speed.
    # 60–100 is a solid, robust choice; 80 is a good middle ground.
    beam_width = 80

    return max_depth, beam_width


def beam_search(rows, max_time, posterior):
    """
    Beam search over plans for env-5 (large maps).

    We grow sequences step by step, always keeping only the best 'beam_width'
    plans (by rating) at each depth.
    """
    max_depth, beam_width = choose_beam_params(rows, max_time)

    # Evaluate the empty plan for initialization
    empty_sc, empty_et = compute_success_and_time(rows, max_time, posterior, [])
    empty_rating = plan_rating(empty_sc, empty_et, max_time)

    best_plan = []
    best_sc = empty_sc
    best_et = empty_et
    best_rating = empty_rating

    # Beam: list of (dirs_list, sc, et, rating)
    beam = [(best_plan, best_sc, best_et, best_rating)]

    for depth in range(1, max_depth + 1):
        candidates = []

        for dirs, _, _, _ in beam:
            for d in DIR_NAMES:
                new_dirs = dirs + [d]
                if is_pruned_sequence(new_dirs):
                    continue

                sc, et = compute_success_and_time(rows, max_time, posterior, new_dirs)
                r = plan_rating(sc, et, max_time)
                candidates.append((new_dirs, sc, et, r))

        if not candidates:
            break

        # Keep the best 'beam_width' sequences by rating
        candidates.sort(key=lambda x: x[3])
        beam = candidates[:beam_width]

        # Track global best
        top_plan, top_sc, top_et, top_r = beam[0]
        if (top_r < best_rating) or (
            top_r == best_rating and (top_sc > best_sc or (top_sc == best_sc and top_et < best_et))
        ):
            best_plan = top_plan
            best_sc = top_sc
            best_et = top_et
            best_rating = top_r

    return best_plan, best_sc, best_et, best_rating


def find_best_plan(percept):
    """
    Wrapper: chooses exhaustive search for small maps (env-1..4)
    and beam search for env-5 (15x15, max-time=24).
    """
    rows = percept["map"].split("\n")
    posterior, max_time = build_posterior(rows, percept)

    h, w = len(rows), len(rows[0])

    if h <= 5 and w <= 5 and max_time <= 6.1:
        # env-1..4
        return exhaustive_search(rows, max_time, posterior)
    else:
        # env-5 (15x15, 24h)
        return beam_search(rows, max_time, posterior)


# ================================================================
# Server Interaction
# ================================================================
def run_once(cfg):
    base_url = cfg["url"].rstrip("/")
    env = cfg["env"]
    agent = cfg["agent"]
    pwd = cfg["pwd"]

    endpoint = f"{base_url}/act/{env}"
    headers = {"Content-Type": "application/json"}

    print("\n" + "=" * 70)
    print(f"🔗 Connecting to environment: {env}")
    print("=" * 70)

    # 1) Request a task
    first_payload = {
        "protocol_version": 1,
        "agent": agent,
        "pwd": pwd,
        "actions": [],
        "parallel_runs": False,
    }

    print("→ Requesting task from server...")
    r = requests.put(endpoint, headers=headers, json=first_payload)
    print(f"HTTP {r.status_code}")
    if r.status_code != 200:
        print("❌ Failed to retrieve task.")
        return

    data = r.json()
    action_reqs = data.get("action_requests", [])
    if not action_reqs:
        print("⚠️ No action requests received.")
        return

    ar = action_reqs[0]
    run_id = ar["run"]
    act_no = ar["act_no"]
    percept = ar["percept"]

    print("\n🗺️  MAP:")
    for row in percept["map"].split("\n"):
        print("   ", row)
    print("\n📡 Observations:")
    for k, v in percept["observations"].items():
        print(f"   {k:15}: {v}")
    print(f"⏱️  Max-time: {percept['max-time']}")

    # 2) Compute best plan
    best_dirs, sc, et, rating = find_best_plan(percept)
    plan_tokens = go_tokens(best_dirs)

    print("\n🤖 Selected plan:")
    if plan_tokens:
        print("   " + " → ".join(plan_tokens))
    else:
        print("   (empty plan)")

    print("\n📈 Evaluation:")
    print(f"   Success-chance : {sc:.6f}")
    print(f"   Expected-time  : {et:.6f}")
    print(f"   Rating (r)     : {rating:.6f}")

    # 3) Send plan
    plan_action = {
        "run": run_id,
        "act_no": act_no,
        "action": {
            "actions": plan_tokens,
            "success-chance": sc,
            "expected-time": et,
        },
    }

    second_payload = {
        "protocol_version": 1,
        "agent": agent,
        "pwd": pwd,
        "actions": [plan_action],
        "parallel_runs": False,
    }

    print("\n→ Sending plan back to server...")
    r2 = requests.put(endpoint, headers=headers, json=second_payload)
    print(f"HTTP {r2.status_code}")

    if r2.status_code != 200:
        print("❌ Failed to send plan.")
        return

    server_reply = r2.json()
    finished = server_reply.get("finished_runs", {})
    messages = server_reply.get("messages", [])

    if finished:
        print("\n✅ Finished runs:")
        for rid, val in finished.items():
            print(f"   Run {rid}: rating = {val}")

    if messages:
        print("\n📢 Server messages:")
        for msg in messages:
            print(f"   • {msg['content']} (run {msg['run']})")

    print("\n" + "=" * 70 + "\n")


# ================================================================
# Entry Point
# ================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="env-3.json",  # change to "env-5.json" when you mostly work on env-5
        help="Which config file to use (e.g., env-1.json, env-2.json, ...)",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_once(cfg)


if __name__ == "__main__":
    main()
