def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import math
    import random

    start = time.time()
    eps = 1e-12

    num_planes = int(instance["num_planes"])
    num_runways = int(instance["num_runways"])
    planes = instance["planes"]
    separation = instance["separation"]

    def now():
        return time.time()

    def remaining():
        return time_limit_s - (now() - start)

    def plane_data(i):
        p = planes[i - 1]
        return (
            float(p.get("earliest", 0.0)),
            float(p.get("target", 0.0)),
            float(p.get("latest", 0.0)),
            float(p.get("penalty_early", 0.0)),
            float(p.get("penalty_late", 0.0)),
        )

    def penalty(i, t):
        e, tar, _, pe, pl = plane_data(i)
        if t < tar:
            return (tar - t) * pe
        if t > tar:
            return (t - tar) * pl
        return 0.0

    def insert_into_runway(seq, plane_id):
        """Return best insertion (pos, time, cost) into sorted seq, or None."""
        e, tar, l, _, _ = plane_data(plane_id)
        m = len(seq)
        best = None
        # positions 0..m
        for pos in range(m + 1):
            lb = e
            ub = l
            if pos > 0:
                prev = seq[pos - 1][0]
                lb = max(lb, seq[pos - 1][1] + float(separation[prev - 1][plane_id - 1]))
            if pos < m:
                nxt = seq[pos][0]
                ub = min(ub, seq[pos][1] - float(separation[plane_id - 1][nxt - 1]))
            if lb <= ub + eps:
                t = min(max(tar, lb), ub)
                c = penalty(plane_id, t)
                if best is None or c < best[2] - 1e-12 or (abs(c - best[2]) <= 1e-12 and abs(t - tar) < abs(best[1] - tar)):
                    best = (pos, t, c)
        return best

    def build_schedule(order):
        runways = [[] for _ in range(num_runways)]
        assigned = {}
        for pid in order:
            best = None
            best_r = None
            best_pos = None
            best_t = None
            for r in range(num_runways):
                ins = insert_into_runway(runways[r], pid)
                if ins is None:
                    continue
                pos, t, c = ins
                if best is None or c < best - 1e-12:
                    best = c
                    best_r = r
                    best_pos = pos
                    best_t = t
            if best_r is None:
                return None
            runways[best_r].insert(best_pos, (pid, best_t))
            assigned[pid] = {"landing_time": float(best_t), "runway": best_r + 1}
        return assigned

    def validate(schedule):
        if "validate_schedule" in tools:
            ok, _ = tools["validate_schedule"](schedule)
            return ok
        if "is_feasible" in tools:
            ok, _ = tools["is_feasible"]({"schedule": schedule})
            return ok
        return True

    def obj(schedule):
        if "objective" in tools:
            try:
                return float(tools["objective"]({"schedule": schedule}))
            except Exception:
                pass
        total = 0.0
        for i in range(1, num_planes + 1):
            total += penalty(i, schedule[i]["landing_time"])
        return total

    # Candidate orders: target, appearance if present, slack, random perturbations
    idxs = list(range(1, num_planes + 1))
    target_order = sorted(idxs, key=lambda i: (plane_data(i)[1], plane_data(i)[2] - plane_data(i)[0], i))
    if "appearance" in planes[0]:
        appearance_order = sorted(idxs, key=lambda i: (float(planes[i - 1].get("appearance", 0.0)), plane_data(i)[1], i))
    else:
        appearance_order = target_order[:]
    tight_order = sorted(idxs, key=lambda i: (plane_data(i)[2] - plane_data(i)[0], plane_data(i)[1], i))

    candidates = [target_order, appearance_order, tight_order]
    rng = random.Random(0)

    # A few randomized restarts around target order
    base = target_order[:]
    for _ in range(min(6, max(1, num_planes // 8))):
        perm = base[:]
        rng.shuffle(perm)
        perm.sort(key=lambda i: (plane_data(i)[1] + rng.uniform(-0.25, 0.25) * max(1.0, plane_data(i)[2] - plane_data(i)[0]), i))
        candidates.append(perm)

    best_schedule = None
    best_obj = float("inf")

    # Try available helper constructors first if time permits
    if remaining() > 0.02 and "greedy_target_time_construct" in tools:
        try:
            sch = tools["greedy_target_time_construct"]()
            if sch and validate(sch):
                v = obj(sch)
                best_schedule, best_obj = sch, v
        except Exception:
            pass
    if remaining() > 0.02 and "construct_by_appearance_order" in tools:
        try:
            sch = tools["construct_by_appearance_order"]()
            if sch and validate(sch):
                v = obj(sch)
                if v < best_obj - 1e-12:
                    best_schedule, best_obj = sch, v
        except Exception:
            pass

    for order in candidates:
        if remaining() <= 0.01:
            break
        sch = build_schedule(order)
        if sch is not None and validate(sch):
            v = obj(sch)
            if v < best_obj - 1e-12:
                best_schedule, best_obj = sch, v

    # If construction failed, try MILP tool
    if best_schedule is None and remaining() > 0.1 and "ilp_aircraft_landing" in tools:
        try:
            sch = tools["ilp_aircraft_landing"](time_limit_s=min(remaining(), max(0.1, time_limit_s * 0.6)))
            if sch and validate(sch):
                best_schedule = sch
                best_obj = obj(sch)
        except Exception:
            pass

    # Local search: swaps and reassignment if tools exist
    if best_schedule is not None and remaining() > 0.02:
        cur = best_schedule
        cur_obj = best_obj

        if "apply_swap_landings" in tools:
            try:
                tlim = max(0.01, min(remaining(), time_limit_s * 0.5))
                sch = tools["apply_swap_landings"](cur, t_limit=tlim)
                if sch and validate(sch):
                    v = obj(sch)
                    if v < cur_obj - 1e-12:
                        cur, cur_obj = sch, v
            except Exception:
                pass

        if "apply_reassign_runway" in tools:
            # Greedy single-plane moves guided by conflict/load intuition
            for _ in range(2):
                if remaining() <= 0.02:
                    break
                improved = False
                plane_ids = list(range(1, num_planes + 1))
                rng.shuffle(plane_ids)
                for pid in plane_ids:
                    if remaining() <= 0.01:
                        break
                    current_r = cur[pid]["runway"]
                    best_local = cur
                    best_local_obj = cur_obj
                    for r in range(1, num_runways + 1):
                        if r == current_r:
                            continue
                        try:
                            cand = tools["apply_reassign_runway"](cur, plane=pid, runway=r)
                        except Exception:
                            continue
                        if cand and validate(cand):
                            v = obj(cand)
                            if v < best_local_obj - 1e-12:
                                best_local, best_local_obj = cand, v
                    if best_local_obj < cur_obj - 1e-12:
                        cur, cur_obj = best_local, best_local_obj
                        improved = True
                        break
                if not improved:
                    break

        # One more swap pass if time remains
        if remaining() > 0.02 and "apply_swap_landings" in tools:
            try:
                sch = tools["apply_swap_landings"](cur, t_limit=max(0.01, min(remaining(), time_limit_s * 0.3)))
                if sch and validate(sch):
                    v = obj(sch)
                    if v < cur_obj - 1e-12:
                        cur, cur_obj = sch, v
            except Exception:
                pass

        best_schedule, best_obj = cur, cur_obj

    # Final fallback: construct a simple feasible schedule by sequential packing if needed
    if best_schedule is None:
        # Try a deterministic sequential packing over target order, then appearance
        for order in (target_order, appearance_order, tight_order):
            if remaining() <= 0.01:
                break
            sch = build_schedule(order)
            if sch is not None and validate(sch):
                best_schedule = sch
                break

    # Absolute fallback: trivial single-runway packing, only if feasible
    if best_schedule is None:
        seq = []
        sch = {}
        ok = True
        for pid in target_order:
            ins = insert_into_runway(seq, pid)
            if ins is None:
                ok = False
                break
            pos, t, _ = ins
            seq.insert(pos, (pid, t))
            sch[pid] = {"landing_time": float(t), "runway": 1}
        if ok and validate(sch):
            best_schedule = sch

    # As a last resort, if somehow still none, build a minimally valid dict structure
    # (This should not happen on valid instances, but avoids crashing.)
    if best_schedule is None:
        # Try to use direct target times and round-robin runways; may be infeasible but structured.
        sch = {}
        for i in range(1, num_planes + 1):
            e, tar, l, _, _ = plane_data(i)
            t = min(max(tar, e), l)
            sch[i] = {"landing_time": float(t), "runway": 1 + ((i - 1) % num_runways)}
        best_schedule = sch

    return {"schedule": best_schedule}