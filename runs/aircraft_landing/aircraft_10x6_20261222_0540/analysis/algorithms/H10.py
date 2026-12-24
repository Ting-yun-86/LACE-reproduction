def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import math
    import random

    start = time.time()
    time_limit_s = max(0.01, float(time_limit_s))
    deadline = start + 0.98 * time_limit_s

    num_planes = int(instance["num_planes"])
    num_runways = int(instance["num_runways"])
    planes = instance["planes"]
    separation = instance["separation"]

    rng = random.Random(0)

    def time_left():
        return deadline - time.time()

    def plane_info(i):
        p = planes[i - 1]
        return (
            float(p["earliest"]),
            float(p["target"]),
            float(p["latest"]),
            float(p["penalty_early"]),
            float(p["penalty_late"]),
        )

    def sep(i, j):
        return float(separation[i - 1][j - 1])

    def penalty_of_time(i, t):
        e, target, l, pe, pl = plane_info(i)
        if t < target:
            return (target - t) * pe
        if t > target:
            return (t - target) * pl
        return 0.0

    def schedule_penalty(schedule):
        return sum(penalty_of_time(i, schedule[i]["landing_time"]) for i in range(1, num_planes + 1))

    def validate(schedule):
        if not isinstance(schedule, dict) or len(schedule) != num_planes:
            return False
        for i in range(1, num_planes + 1):
            e = schedule.get(i)
            if not isinstance(e, dict) or "landing_time" not in e or "runway" not in e:
                return False
            r = e["runway"]
            if not isinstance(r, int) or r < 1 or r > num_runways:
                return False
            t = e["landing_time"]
            a, _, b, _, _ = plane_info(i)
            if t < a - 1e-9 or t > b + 1e-9:
                return False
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

    def runway_load(r, schedule):
        lst = [(pid, schedule[pid]["landing_time"]) for pid in schedule if schedule[pid]["runway"] == r]
        lst.sort(key=lambda x: x[1])
        return lst

    def greedy_insert_state(state, pid):
        # state: dict runway -> sorted list of (pid, t), and schedule
        e, target, l, _, _ = plane_info(pid)
        best = None
        for r in range(1, num_runways + 1):
            seq = state["runways"][r]
            for idx in range(len(seq) + 1):
                lo = e
                hi = l
                if idx > 0:
                    p_prev, t_prev = seq[idx - 1]
                    lo = max(lo, t_prev + sep(p_prev, pid))
                if idx < len(seq):
                    p_next, t_next = seq[idx]
                    hi = min(hi, t_next - sep(pid, p_next))
                if lo <= hi + 1e-12:
                    t = min(max(target, lo), hi)
                    pen = penalty_of_time(pid, t)
                    # prefer tighter slots and less deviation
                    key = (pen, abs(t - target), hi - lo, r, idx)
                    if best is None or key < best[0]:
                        best = (key, r, t, idx)
        if best is None:
            return None
        _, r, t, idx = best
        new_state = {
            "runways": {rr: list(seq) for rr, seq in state["runways"].items()},
            "schedule": {k: {"landing_time": float(v["landing_time"]), "runway": int(v["runway"])}
                         for k, v in state["schedule"].items()},
        }
        seq = new_state["runways"][r]
        seq.insert(idx, (pid, t))
        new_state["schedule"][pid] = {"landing_time": float(t), "runway": int(r)}
        return new_state

    def build_from_order(order):
        state = {"runways": {r: [] for r in range(1, num_runways + 1)}, "schedule": {}}
        for pid in order:
            if time_left() <= 0.02:
                return None
            nxt = greedy_insert_state(state, pid)
            if nxt is None:
                return None
            state = nxt
        return state["schedule"]

    def orderings():
        ids = list(range(1, num_planes + 1))
        info = {i: plane_info(i) for i in ids}
        urgency = lambda i: (info[i][2] - info[i][0], info[i][2], info[i][1], i)
        return [
            sorted(ids, key=lambda i: (info[i][1], info[i][0], info[i][2], i)),
            sorted(ids, key=lambda i: (info[i][0], info[i][2], info[i][1], i)),
            sorted(ids, key=urgency),
            sorted(ids, key=lambda i: (-(info[i][3] + info[i][4]), info[i][1], i)),
            sorted(ids, key=lambda i: (info[i][2], info[i][1], info[i][0], i)),
            list(reversed(sorted(ids, key=lambda i: (info[i][1], info[i][0], i)))),
        ]

    def randomized_order(base):
        # small perturbation by local adjacent swaps
        arr = list(base)
        k = max(1, len(arr) // 12)
        for _ in range(k):
            if len(arr) < 2:
                break
            a = rng.randrange(len(arr) - 1)
            if rng.random() < 0.5:
                arr[a], arr[a + 1] = arr[a + 1], arr[a]
        return arr

    def repair_with_tools(schedule):
        best = schedule
        best_val = schedule_penalty(best) if validate(best) else float("inf")
        improved = True
        rounds = 0
        while improved and time_left() > 0.03 and rounds < 3:
            improved = False
            rounds += 1

            if "apply_swap_landings" in tools and time_left() > 0.05:
                try:
                    cand = tools["apply_swap_landings"](best, t_limit=max(0.05, min(0.8, time_left() * 0.4)))
                    if cand and validate(cand):
                        v = schedule_penalty(cand)
                        if v + 1e-12 < best_val:
                            best, best_val = cand, v
                            improved = True
                            continue
                except Exception:
                    pass

            # targeted relocations via provided tool
            order = sorted(range(1, num_planes + 1),
                           key=lambda i: penalty_of_time(i, best[i]["landing_time"]),
                           reverse=True)
            for pid in order[: max(3, min(10, num_planes))]:
                if time_left() <= 0.03:
                    break
                curr = best[pid]["runway"]
                for r in range(1, num_runways + 1):
                    if r == curr and num_runways == 1:
                        continue
                    try:
                        cand = tools["apply_reassign_runway"](best, pid, r) if "apply_reassign_runway" in tools else None
                    except Exception:
                        cand = None
                    if cand and validate(cand):
                        v = schedule_penalty(cand)
                        if v + 1e-12 < best_val:
                            best, best_val = cand, v
                            improved = True
                            break
                if improved:
                    break
        return best

    best_schedule = None
    best_val = float("inf")

    # 1) Multiple greedy constructions with deterministic and perturbed orderings.
    base_orders = orderings()
    candidate_orders = []
    for base in base_orders:
        candidate_orders.append(base)
        if num_planes >= 12:
            candidate_orders.append(randomized_order(base))
            candidate_orders.append(randomized_order(base))
    for ord_ in candidate_orders:
        if time_left() <= 0.04:
            break
        sched = build_from_order(ord_)
        if sched is not None and validate(sched):
            v = schedule_penalty(sched)
            if v < best_val:
                best_schedule, best_val = sched, v

    # 2) Use built-in constructors as fallback warm starts.
    if best_schedule is None and time_left() > 0.05:
        for name in ("greedy_target_time_construct", "construct_by_appearance_order"):
            if name in tools and time_left() > 0.04:
                try:
                    sched = tools[name]()
                    if sched is not None and validate(sched):
                        v = schedule_penalty(sched)
                        if v < best_val:
                            best_schedule, best_val = sched, v
                except Exception:
                    pass

    # 3) Exact-ish fallback if available.
    if best_schedule is None and "ilp_aircraft_landing" in tools and time_left() > 0.08:
        try:
            sched = tools["ilp_aircraft_landing"](time_limit_s=max(0.05, min(1.8, time_left() * 0.7)))
            if sched is not None and validate(sched):
                v = schedule_penalty(sched)
                if v < best_val:
                    best_schedule, best_val = sched, v
        except Exception:
            pass

    # 4) Last-resort constructive repair: cyclic runway assignment on target-clamped times,
    # then try to refine by greedy reorderings.
    if best_schedule is None:
        base = {}
        for i in range(1, num_planes + 1):
            e, t, l, _, _ = plane_info(i)
            base[i] = {"landing_time": float(min(max(t, e), l)), "runway": int((i - 1) % num_runways + 1)}
        if validate(base):
            best_schedule = base
            best_val = schedule_penalty(base)

    # 5) Local refinement.
    if best_schedule is not None and time_left() > 0.03:
        try:
            improved = repair_with_tools(best_schedule)
            if improved is not None and validate(improved):
                v = schedule_penalty(improved)
                if v <= best_val + 1e-12:
                    best_schedule, best_val = improved, v
        except Exception:
            pass

    # 6) If still invalid, try one more greedy pass with strongest order.
    if best_schedule is None or not validate(best_schedule):
        for ord_ in candidate_orders[: min(len(candidate_orders), 8)]:
            sched = build_from_order(ord_)
            if sched is not None and validate(sched):
                best_schedule = sched
                break

    # Guaranteed output shape.
    if best_schedule is None:
        best_schedule = {}
        for i in range(1, num_planes + 1):
            e, t, l, _, _ = plane_info(i)
            best_schedule[i] = {"landing_time": float(min(max(t, e), l)), "runway": 1}

    out = {"schedule": {}}
    for i in range(1, num_planes + 1):
        e = best_schedule[i]
        out["schedule"][i] = {
            "landing_time": float(e["landing_time"]),
            "runway": int(e["runway"]),
        }
    return out