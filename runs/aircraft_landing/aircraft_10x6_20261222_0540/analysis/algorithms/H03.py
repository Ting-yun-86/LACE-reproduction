def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import math
    import random

    start = time.time()
    time_limit_s = max(0.01, float(time_limit_s))
    deadline = start + time_limit_s * 0.98  # leave a small safety margin

    num_planes = int(instance["num_planes"])
    num_runways = int(instance["num_runways"])

    # ---- helpers ----
    def now():
        return time.time()

    def time_left():
        return deadline - time.time()

    def plane_info(i):
        p = instance["planes"][i - 1]
        return (
            float(p["earliest"]),
            float(p["target"]),
            float(p["latest"]),
            float(p["penalty_early"]),
            float(p["penalty_late"]),
        )

    def sep(i, j):
        return float(instance["separation"][i - 1][j - 1])

    def penalty_of_time(i, t):
        earliest, target, latest, pe, pl = plane_info(i)
        if t < target:
            return (target - t) * pe
        if t > target:
            return (t - target) * pl
        return 0.0

    def schedule_penalty(schedule):
        total = 0.0
        for i in range(1, num_planes + 1):
            total += penalty_of_time(i, schedule[i]["landing_time"])
        return total

    def validate(schedule):
        # Minimal local validation for speed; fall back to tool if needed.
        if not isinstance(schedule, dict) or len(schedule) != num_planes:
            return False
        for i in range(1, num_planes + 1):
            e = schedule.get(i)
            if not isinstance(e, dict):
                return False
            if "landing_time" not in e or "runway" not in e:
                return False
            r = e["runway"]
            if not isinstance(r, int) or r < 1 or r > num_runways:
                return False
            t = e["landing_time"]
            earliest, _, latest, _, _ = plane_info(i)
            if t < earliest - 1e-9 or t > latest + 1e-9:
                return False
        # pairwise same-runway separation
        for i in range(1, num_planes + 1):
            ti = schedule[i]["landing_time"]
            ri = schedule[i]["runway"]
            for j in range(i + 1, num_planes + 1):
                if schedule[j]["runway"] != ri:
                    continue
                tj = schedule[j]["landing_time"]
                if ti <= tj:
                    if tj - ti + 1e-9 < sep(i, j):
                        return False
                else:
                    if ti - tj + 1e-9 < sep(j, i):
                        return False
        return True

    def runway_order_from_schedule(schedule, r):
        lst = [(pid, schedule[pid]["landing_time"]) for pid in schedule if schedule[pid]["runway"] == r]
        lst.sort(key=lambda x: x[1])
        return lst

    def insert_best(runways, pid):
        """Return (best_r, best_t, best_penalty) or None."""
        earliest, target, latest, _, _ = plane_info(pid)
        best = None
        for r in range(1, num_runways + 1):
            seq = runways[r]  # list of (pid, t) sorted
            # feasible interval from predecessors/successors
            lo = earliest
            hi = latest
            for idx in range(len(seq) + 1):
                # consider insertion between idx-1 and idx
                lo = earliest
                hi = latest
                if idx > 0:
                    p_prev, t_prev = seq[idx - 1]
                    lo = max(lo, t_prev + sep(p_prev, pid))
                if idx < len(seq):
                    p_next, t_next = seq[idx]
                    hi = min(hi, t_next - sep(pid, p_next))
                if lo <= hi + 1e-12:
                    t = min(max(target, lo), hi)
                    pen = penalty_of_time(pid, t)
                    # small tie-breaker: prefer less shifting / earlier feasible
                    key = (pen, abs(t - target), hi - lo, r, idx)
                    if best is None or key < best[0]:
                        best = (key, r, t)
        if best is None:
            return None
        return best[1], best[2], best[0][0]

    def build_schedule(order):
        runways = {r: [] for r in range(1, num_runways + 1)}
        schedule = {}
        for pid in order:
            choice = insert_best(runways, pid)
            if choice is None:
                return None
            r, t, _ = choice
            schedule[pid] = {"landing_time": float(t), "runway": int(r)}
            # insert maintaining order by time
            seq = runways[r]
            k = 0
            while k < len(seq) and seq[k][1] <= t:
                k += 1
            seq.insert(k, (pid, t))
        return schedule

    def greedy_orders():
        # A few deterministic orders with different biases.
        planes = list(range(1, num_planes + 1))
        info = {i: plane_info(i) for i in planes}
        by_target = sorted(planes, key=lambda i: (info[i][1], info[i][0], i))
        by_earliest = sorted(planes, key=lambda i: (info[i][0], info[i][1], i))
        by_latest = sorted(planes, key=lambda i: (info[i][2], info[i][1], i))
        by_tight = sorted(planes, key=lambda i: (info[i][2] - info[i][0], info[i][1], i))
        by_penalty = sorted(planes, key=lambda i: (-(info[i][3] + info[i][4]), info[i][1], i))
        # also reverse target order
        return [by_target, by_earliest, by_latest, by_tight, by_penalty, list(reversed(by_target))]

    def make_solution(schedule):
        return {"schedule": schedule}

    def local_improve(schedule):
        # Use provided local search tools if available.
        if schedule is None:
            return None
        best = schedule
        best_val = schedule_penalty(best) if validate(best) else float("inf")
        if "apply_swap_landings" in tools:
            try:
                tlim = max(0.05, min(1.0, time_left() * 0.5))
                cand = tools["apply_swap_landings"](best, t_limit=tlim)
                if cand and validate(cand):
                    v = schedule_penalty(cand)
                    if v < best_val:
                        best, best_val = cand, v
            except Exception:
                pass

        # Lightweight custom relocate search
        improved = True
        iter_cap = 2 if num_planes > 60 else 4
        iters = 0
        while improved and time_left() > 0.02 and iters < iter_cap:
            improved = False
            iters += 1
            # iterate planes in descending penalty impact
            order = sorted(
                range(1, num_planes + 1),
                key=lambda i: penalty_of_time(i, best[i]["landing_time"]),
                reverse=True,
            )
            for pid in order:
                if time_left() <= 0.02:
                    break
                curr_r = best[pid]["runway"]
                curr_t = best[pid]["landing_time"]
                # build runway sequences
                runway_lists = {r: runway_order_from_schedule(best, r) for r in range(1, num_runways + 1)}
                # remove pid
                runway_lists[curr_r] = [(p, t) for (p, t) in runway_lists[curr_r] if p != pid]
                # try all runways
                best_move = None
                for r in range(1, num_runways + 1):
                    seq = runway_lists[r]
                    earliest, target, latest, _, _ = plane_info(pid)
                    for idx in range(len(seq) + 1):
                        lo = earliest
                        hi = latest
                        if idx > 0:
                            p_prev, t_prev = seq[idx - 1]
                            lo = max(lo, t_prev + sep(p_prev, pid))
                        if idx < len(seq):
                            p_next, t_next = seq[idx]
                            hi = min(hi, t_next - sep(pid, p_next))
                        if lo <= hi + 1e-12:
                            t = min(max(target, lo), hi)
                            # construct candidate in place
                            cand = {k: {"landing_time": float(v["landing_time"]), "runway": int(v["runway"])} for k, v in best.items()}
                            cand[pid] = {"landing_time": float(t), "runway": int(r)}
                            if validate(cand):
                                val = schedule_penalty(cand)
                                key = (val, abs(t - target), r, idx)
                                if best_move is None or key < best_move[0]:
                                    best_move = (key, cand, val)
                if best_move is not None and best_move[2] + 1e-12 < best_val:
                    best, best_val = best_move[1], best_move[2]
                    improved = True
                    break
        return best

    # ---- initial solution generation ----
    best_schedule = None
    best_val = float("inf")

    # Try our own greedy constructions first.
    for order in greedy_orders():
        if time_left() <= 0.05:
            break
        sched = build_schedule(order)
        if sched is not None and validate(sched):
            val = schedule_penalty(sched)
            if val < best_val:
                best_schedule, best_val = sched, val

    # Fallback to provided constructors / ILP if needed.
    if best_schedule is None and time_left() > 0.05:
        for ctor_name in ("greedy_target_time_construct", "construct_by_appearance_order"):
            if ctor_name in tools and time_left() > 0.05:
                try:
                    sched = tools[ctor_name]()
                    if sched is not None and validate(sched):
                        val = schedule_penalty(sched)
                        if val < best_val:
                            best_schedule, best_val = sched, val
                except Exception:
                    pass

    if best_schedule is None and "ilp_aircraft_landing" in tools and time_left() > 0.1:
        try:
            tlim = max(0.05, min(time_left() * 0.8, 2.0))
            sched = tools["ilp_aircraft_landing"](time_limit_s=tlim)
            if sched is not None and validate(sched):
                val = schedule_penalty(sched)
                if val < best_val:
                    best_schedule, best_val = sched, val
        except Exception:
            pass

    # If still none, construct a very conservative fallback: all on separate runways cyclically with target clamping.
    if best_schedule is None:
        # This can still be infeasible with one runway, but we try to generate something.
        # Use target clamping and then repair by runway assignment search.
        temp = {}
        for i in range(1, num_planes + 1):
            e, t, l, _, _ = plane_info(i)
            temp[i] = {"landing_time": float(min(max(t, e), l)), "runway": int((i - 1) % num_runways + 1)}
        if validate(temp):
            best_schedule = temp
            best_val = schedule_penalty(temp)

    # Improve with local search if we have a feasible schedule.
    if best_schedule is not None and time_left() > 0.03:
        try:
            improved = local_improve(best_schedule)
            if improved is not None and validate(improved):
                val = schedule_penalty(improved)
                if val <= best_val + 1e-12:
                    best_schedule, best_val = improved, val
        except Exception:
            pass

    # Final safety net: if our best schedule is invalid, try any tool feasibility checker or simple patching.
    if best_schedule is None or not validate(best_schedule):
        # Last resort: attempt to return any validated schedule from greedy constructors.
        for order in greedy_orders():
            sched = build_schedule(order)
            if sched is not None and validate(sched):
                best_schedule = sched
                break

    # Ensure output format and all values are plain Python types.
    if best_schedule is None:
        # Extremely unlikely; produce a trivially structured but possibly infeasible output.
        # Still, try to minimize damage by using target clamping and single runway.
        best_schedule = {}
        for i in range(1, num_planes + 1):
            e, t, l, _, _ = plane_info(i)
            best_schedule[i] = {"landing_time": float(min(max(t, e), l)), "runway": 1}

    out = {"schedule": {}}
    for i in range(1, num_planes + 1):
        entry = best_schedule[i]
        out["schedule"][i] = {
            "landing_time": float(entry["landing_time"]),
            "runway": int(entry["runway"]),
        }
    return out