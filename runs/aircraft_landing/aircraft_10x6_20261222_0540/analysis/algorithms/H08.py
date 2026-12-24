def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import random

    t0 = time.time()
    deadline = t0 + max(0.0, float(time_limit_s)) * 0.985
    rng = random.Random(0xC0B1D1)

    n = int(instance["num_planes"])
    R = int(instance["num_runways"])
    planes = instance["planes"]
    sep = instance["separation"]

    validate_schedule = tools.get("validate_schedule")
    objective = tools.get("objective")
    greedy_target_time_construct = tools.get("greedy_target_time_construct")
    construct_by_appearance_order = tools.get("construct_by_appearance_order")
    ilp_aircraft_landing = tools.get("ilp_aircraft_landing")
    apply_swap_landings = tools.get("apply_swap_landings")
    apply_reassign_runway = tools.get("apply_reassign_runway")

    def now():
        return time.time()

    def left():
        return deadline - now()

    # Pre-extract arrays for speed
    earliest = [0.0] * (n + 1)
    target = [0.0] * (n + 1)
    latest = [0.0] * (n + 1)
    pe = [0.0] * (n + 1)
    pl = [0.0] * (n + 1)
    app = [0.0] * (n + 1)
    for i in range(1, n + 1):
        p = planes[i - 1]
        earliest[i] = float(p["earliest"])
        target[i] = float(p["target"])
        latest[i] = float(p["latest"])
        pe[i] = float(p["penalty_early"])
        pl[i] = float(p["penalty_late"])
        app[i] = float(p.get("appearance", earliest[i]))

    def sep_ij(i, j):
        return float(sep[i - 1][j - 1])

    def penalty(i, x):
        tg = target[i]
        if x < tg:
            return (tg - x) * pe[i]
        if x > tg:
            return (x - tg) * pl[i]
        return 0.0

    def schedule_cost(schedule):
        if objective is not None:
            try:
                return float(objective({"schedule": schedule}))
            except Exception:
                pass
        s = 0.0
        for i in range(1, n + 1):
            s += penalty(i, float(schedule[i]["landing_time"]))
        return s

    def is_valid(schedule):
        if validate_schedule is not None:
            try:
                ok, _ = validate_schedule(schedule)
                return bool(ok)
            except Exception:
                return False
        if not isinstance(schedule, dict) or len(schedule) != n:
            return False
        for i in range(1, n + 1):
            ent = schedule.get(i)
            if not isinstance(ent, dict):
                return False
            if "landing_time" not in ent or "runway" not in ent:
                return False
            rr = ent["runway"]
            if not isinstance(rr, int) or rr < 1 or rr > R:
                return False
            x = float(ent["landing_time"])
            if x < earliest[i] - 1e-9 or x > latest[i] + 1e-9:
                return False
        for i in range(1, n + 1):
            ti = float(schedule[i]["landing_time"])
            ri = int(schedule[i]["runway"])
            for j in range(i + 1, n + 1):
                if int(schedule[j]["runway"]) != ri:
                    continue
                tj = float(schedule[j]["landing_time"])
                if ti <= tj:
                    if tj - ti + 1e-9 < sep_ij(i, j):
                        return False
                else:
                    if ti - tj + 1e-9 < sep_ij(j, i):
                        return False
        return True

    # --- fast sequential packing helpers ---
    def pack_sequence(seq):
        """Return dict plane->time for a single runway sequence if feasible, else None."""
        m = len(seq)
        if m == 0:
            return {}
        ub = [0.0] * m
        # backward upper bounds
        for k in range(m - 1, -1, -1):
            pid = seq[k]
            u = latest[pid]
            # only a small local loop; sequences per runway are usually modest
            for h in range(k + 1, m):
                q = seq[h]
                u2 = ub[h] - sep_ij(pid, q)
                if u2 < u:
                    u = u2
            ub[k] = u

        times = {}
        prev_pid = 0
        prev_t = 0.0
        for k, pid in enumerate(seq):
            lo = earliest[pid]
            if prev_pid:
                g = prev_t + sep_ij(prev_pid, pid)
                if g > lo:
                    lo = g
            hi = ub[k]
            if lo > hi + 1e-12:
                return None
            x = target[pid]
            if x < lo:
                x = lo
            elif x > hi:
                x = hi
            times[pid] = float(x)
            prev_pid, prev_t = pid, x
        return times

    def build_from_runway_sequences(seqs):
        sched = {}
        for rr in range(1, R + 1):
            seq = seqs[rr]
            times = pack_sequence(seq)
            if times is None:
                return None
            for pid, x in times.items():
                sched[pid] = {"landing_time": float(x), "runway": int(rr)}
        return sched if len(sched) == n else None

    def insert_best(seq, pid):
        # Try all insertion positions, keep the one with minimal cost after packing.
        best = None
        base_len = len(seq)
        # light pruning: check near target position first, then expand
        positions = list(range(base_len + 1))
        positions.sort(key=lambda pos: abs(pos - base_len // 2))
        for pos in positions:
            cand = seq[:pos] + [pid] + seq[pos:]
            packed = pack_sequence(cand)
            if packed is None:
                continue
            cost = 0.0
            for q in cand:
                cost += penalty(q, packed[q])
            key = (cost, pos)
            if best is None or key < best[0]:
                best = (key, cand)
        return None if best is None else best[1]

    def constructive(order):
        """Greedy insertion over runways; returns feasible schedule or None."""
        seqs = {rr: [] for rr in range(1, R + 1)}
        # Try to place each plane on a runway with minimal incremental penalty
        for idx, pid in enumerate(order):
            if left() <= 0.01:
                break
            best = None
            for rr in range(1, R + 1):
                new_seq = insert_best(seqs[rr], pid)
                if new_seq is None:
                    continue
                packed = pack_sequence(new_seq)
                if packed is None:
                    continue
                run_cost = 0.0
                for q in new_seq:
                    run_cost += penalty(q, packed[q])
                # balance load weakly to avoid overfilling one runway
                score = (run_cost, len(new_seq), rr)
                if best is None or score < best[0]:
                    best = (score, rr, new_seq)
            if best is None:
                return None
            _, rr, new_seq = best
            seqs[rr] = new_seq
        return build_from_runway_sequences(seqs)

    def construct_from_order(order):
        # Slightly cheaper ordered insertion variant
        loads = {rr: [] for rr in range(1, R + 1)}
        for pid in order:
            if left() <= 0.01:
                break
            best = None
            for rr in range(1, R + 1):
                seq = loads[rr]
                m = len(seq)
                # Evaluate all insertion points with local feasibility only
                for pos in range(m + 1):
                    cand = seq[:pos] + [pid] + seq[pos:]
                    packed = pack_sequence(cand)
                    if packed is None:
                        continue
                    x = packed[pid]
                    score = (penalty(pid, x), abs(x - target[pid]), m, rr, pos)
                    if best is None or score < best[0]:
                        best = (score, rr, cand)
            if best is None:
                return None
            _, rr, cand = best
            loads[rr] = cand
        return build_from_runway_sequences(loads)

    def greedy_orders():
        ids = list(range(1, n + 1))
        crit = []
        for i in ids:
            width = latest[i] - earliest[i]
            slack = min(target[i] - earliest[i], latest[i] - target[i])
            c = ((pe[i] + pl[i]) / max(1e-9, width)) + 0.5 / max(1e-9, slack + 1e-9)
            crit.append((c, i))
        crit.sort(reverse=True)
        conflict = [i for _, i in crit]
        return [
            sorted(ids, key=lambda i: (target[i], earliest[i], i)),
            sorted(ids, key=lambda i: (earliest[i], target[i], i)),
            sorted(ids, key=lambda i: (latest[i] - earliest[i], target[i], i)),
            sorted(ids, key=lambda i: (-((pe[i] + pl[i]) / max(1e-9, latest[i] - earliest[i]) + 0.5 / max(1e-9, min(target[i] - earliest[i], latest[i] - target[i]) + 1e-9)), target[i], i)),
            sorted(ids, key=lambda i: (app[i], target[i], i)),
            conflict,
        ]

    def validate_or_none(schedule):
        return schedule if schedule is not None and is_valid(schedule) else None

    def improve_by_swaps(schedule):
        """Limited swap local search; keep the core strategy but cap work hard."""
        if schedule is None or not is_valid(schedule):
            return schedule

        # Build runway sequences
        seqs = {rr: [] for rr in range(1, R + 1)}
        for pid in range(1, n + 1):
            rr = int(schedule[pid]["runway"])
            seqs[rr].append((float(schedule[pid]["landing_time"]), pid))
        for rr in seqs:
            seqs[rr].sort()
            seqs[rr] = [pid for _, pid in seqs[rr]]

        best = schedule
        best_cost = schedule_cost(best)

        # Use a small number of passes and short candidate lists.
        max_passes = 2 if n > 45 else 3
        k_neigh = 8 if n > 40 else 12

        for _pass in range(max_passes):
            if left() <= 0.02:
                break
            improved = False

            # Flatten planes by runway order; try nearby swaps only
            runway_ids = list(range(1, R + 1))
            rng.shuffle(runway_ids)

            # Candidate set: planes with highest penalty contribution are more promising
            contrib = []
            for i in range(1, n + 1):
                x = float(best[i]["landing_time"])
                contrib.append((penalty(i, x), i))
            contrib.sort(reverse=True)
            hot = [i for _, i in contrib[: min(n, 12)]]
            if len(hot) < 2:
                return best

            # Nearest-neighbor candidate pairs around hot planes
            tried = 0
            for i in hot:
                if left() <= 0.01:
                    break
                ri = int(best[i]["runway"])
                # same-runway neighbors and other-runway local candidates
                candidates = []
                for j in range(1, n + 1):
                    if j == i:
                        continue
                    rj = int(best[j]["runway"])
                    # Prefer nearby penalties / similar windows / same runway
                    score = 0.0
                    if rj == ri:
                        score -= 1.0
                    score += abs(float(best[j]["landing_time"]) - float(best[i]["landing_time"]))
                    score += 0.1 * abs(target[j] - target[i])
                    candidates.append((score, j))
                candidates.sort(key=lambda x: x[0])
                cand_js = [j for _, j in candidates[:k_neigh]]

                for j in cand_js:
                    if left() <= 0.005:
                        break
                    tried += 1
                    if tried > 80:  # hard cap for runtime
                        break
                    if int(best[j]["runway"]) == ri and j < i:
                        continue

                    # Swap runway assignments only, then re-pack two affected runways.
                    rj = int(best[j]["runway"])
                    if ri == rj:
                        continue

                    # Prepare runway sequences
                    new_seqs = {rr: list(seq) for rr, seq in seqs.items()}
                    if i in new_seqs[ri]:
                        new_seqs[ri].remove(i)
                    if j in new_seqs[rj]:
                        new_seqs[rj].remove(j)
                    new_seqs[ri].append(j)
                    new_seqs[rj].append(i)

                    # Try pack with stable ordering by current times
                    new_seqs[ri].sort(key=lambda p: (float(best[p]["landing_time"]) if p in best else target[p], p))
                    new_seqs[rj].sort(key=lambda p: (float(best[p]["landing_time"]) if p in best else target[p], p))

                    times_ri = pack_sequence(new_seqs[ri])
                    if times_ri is None:
                        continue
                    times_rj = pack_sequence(new_seqs[rj])
                    if times_rj is None:
                        continue

                    cand = {}
                    ok = True
                    for rr in range(1, R + 1):
                        if rr == ri:
                            seq = new_seqs[ri]
                            times = times_ri
                        elif rr == rj:
                            seq = new_seqs[rj]
                            times = times_rj
                        else:
                            seq = seqs[rr]
                            times = pack_sequence(seq)
                            if times is None:
                                ok = False
                                break
                        for pid in seq:
                            cand[pid] = {"landing_time": float(times[pid]), "runway": int(rr)}
                    if not ok or len(cand) != n:
                        continue
                    if not is_valid(cand):
                        continue
                    c = schedule_cost(cand)
                    if c + 1e-12 < best_cost:
                        best = cand
                        best_cost = c
                        seqs = {rr: [] for rr in range(1, R + 1)}
                        for pid in range(1, n + 1):
                            seqs[int(best[pid]["runway"])].append(pid)
                        for rr in seqs:
                            seqs[rr].sort(key=lambda p: float(best[p]["landing_time"]))
                        improved = True
                        break
                if improved or tried > 80:
                    break
            if not improved:
                break
        return best

    def improve_by_reassign(schedule):
        """Very limited reassign neighborhood; only a few promising planes."""
        if schedule is None or not is_valid(schedule) or left() <= 0.02:
            return schedule
        best = schedule
        best_cost = schedule_cost(best)

        # Focus on high-penalty planes
        contrib = [(penalty(i, float(best[i]["landing_time"])), i) for i in range(1, n + 1)]
        contrib.sort(reverse=True)
        cand_planes = [i for _, i in contrib[: min(n, 10)]]

        for i in cand_planes:
            if left() <= 0.01:
                break
            current_r = int(best[i]["runway"])
            for rr in range(1, R + 1):
                if rr == current_r:
                    continue
                if left() <= 0.005:
                    break
                # use helper if available, but only on a few moves
                moved = None
                if apply_reassign_runway is not None:
                    try:
                        moved = apply_reassign_runway(best, i, rr)
                    except Exception:
                        moved = None
                if moved is None or not is_valid(moved):
                    continue
                c = schedule_cost(moved)
                if c + 1e-12 < best_cost:
                    best = moved
                    best_cost = c
                    break
        return best

    # --- main construction path ---
    best = None

    # Try optional tools first, but keep them tightly time-bounded.
    if left() > 0.08:
        tool_candidates = []
        if greedy_target_time_construct is not None:
            try:
                cand = greedy_target_time_construct()
                if cand is not None and is_valid(cand):
                    tool_candidates.append(cand)
            except Exception:
                pass
        if construct_by_appearance_order is not None and left() > 0.05:
            try:
                cand = construct_by_appearance_order()
                if cand is not None and is_valid(cand):
                    tool_candidates.append(cand)
            except Exception:
                pass
        if ilp_aircraft_landing is not None and left() > 0.15:
            try:
                cand = ilp_aircraft_landing(time_limit_s=max(0.05, min(1.0, left() * 0.4)))
                if cand is not None and is_valid(cand):
                    tool_candidates.append(cand)
            except Exception:
                pass
        if tool_candidates:
            best = min(tool_candidates, key=schedule_cost)

    if best is None:
        # Try a few greedy orders; stop early if time is short.
        for order in greedy_orders():
            if left() <= 0.02:
                break
            cand = construct_from_order(order)
            if cand is not None and is_valid(cand):
                if best is None or schedule_cost(cand) < schedule_cost(best):
                    best = cand

    if best is None:
        # Deterministic fallback: simple target-time schedule distributed by runway.
        best = {}
        for i in range(1, n + 1):
            x = target[i]
            if x < earliest[i]:
                x = earliest[i]
            elif x > latest[i]:
                x = latest[i]
            best[i] = {"landing_time": float(x), "runway": 1 + ((i - 1) % max(1, R))}
        if not is_valid(best):
            # Repair by greedy sequential packing on a single runway if needed.
            order = sorted(range(1, n + 1), key=lambda i: (earliest[i], target[i], i))
            seqs = {rr: [] for rr in range(1, R + 1)}
            for pid in order:
                placed = False
                for rr in range(1, R + 1):
                    cand = seqs[rr] + [pid]
                    times = pack_sequence(cand)
                    if times is None:
                        continue
                    seqs[rr] = cand
                    placed = True
                    break
                if not placed:
                    seqs[1].append(pid)
            repaired = build_from_runway_sequences(seqs)
            if repaired is not None:
                best = repaired

    # Limited improvement phase: quick and time-bounded.
    if best is not None and is_valid(best) and left() > 0.03:
        improved = best
        if apply_swap_landings is not None:
            try:
                # Keep external helper usage bounded by a short time limit.
                cand = apply_swap_landings(improved, t_limit=min(0.25, max(0.05, left() * 0.25)))
                if cand is not None and is_valid(cand) and schedule_cost(cand) < schedule_cost(improved):
                    improved = cand
            except Exception:
                pass

        improved2 = improve_by_swaps(improved)
        if improved2 is not None and is_valid(improved2) and schedule_cost(improved2) <= schedule_cost(improved) + 1e-12:
            improved = improved2

        if left() > 0.01:
            improved3 = improve_by_reassign(improved)
            if improved3 is not None and is_valid(improved3) and schedule_cost(improved3) < schedule_cost(improved):
                improved = improved3

        best = improved

    # Final sanity fallback
    if best is None or not is_valid(best):
        best = {}
        for i in range(1, n + 1):
            x = min(max(target[i], earliest[i]), latest[i])
            best[i] = {"landing_time": float(x), "runway": 1 + ((i - 1) % max(1, R))}

    out = {"schedule": {}}
    for i in range(1, n + 1):
        out["schedule"][i] = {
            "landing_time": float(best[i]["landing_time"]),
            "runway": int(best[i]["runway"]),
        }
    return out