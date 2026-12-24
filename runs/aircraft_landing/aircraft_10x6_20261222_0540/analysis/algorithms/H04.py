def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import random
    import math

    start = time.time()
    deadline = start + max(0.0, float(time_limit_s)) * 0.995
    eps = 1e-12
    rng = random.Random(0xC0B1)

    n = int(instance["num_planes"])
    r = int(instance["num_runways"])
    planes = instance["planes"]
    sep_mat = instance["separation"]

    def time_left():
        return deadline - time.time()

    def plane_info(i):
        p = planes[i - 1]
        return (
            float(p.get("appearance", 0.0)),
            float(p["earliest"]),
            float(p["target"]),
            float(p["latest"]),
            float(p["penalty_early"]),
            float(p["penalty_late"]),
        )

    def penalty(i, t):
        _, _, tar, _, pe, pl = plane_info(i)
        if t < tar:
            return (tar - t) * pe
        if t > tar:
            return (t - tar) * pl
        return 0.0

    def validate_sched(schedule):
        vf = tools.get("validate_schedule")
        if vf is not None:
            ok, _ = vf(schedule)
            return ok
        isf = tools.get("is_feasible")
        if isf is not None:
            try:
                ok, _ = isf({"schedule": schedule})
                return ok
            except Exception:
                return False
        return False

    def obj_sched(schedule):
        op = tools.get("objective")
        if op is not None:
            try:
                return float(op({"schedule": schedule}))
            except Exception:
                pass
        total = 0.0
        for i in range(1, n + 1):
            total += penalty(i, schedule[i]["landing_time"])
        return total

    def build_from_runway_lists(runway_lists):
        schedule = {}
        for rw in range(1, r + 1):
            lst = runway_lists[rw]
            t_prev = None
            p_prev = None
            for pid in lst:
                e, tar, l, _, _, _ = plane_info(pid)
                if p_prev is None:
                    t = min(max(tar, e), l)
                else:
                    t = max(tar, t_prev + float(sep_mat[p_prev - 1][pid - 1]))
                    if t < e:
                        t = e
                if t > l + eps:
                    return None
                schedule[pid] = {"landing_time": float(t), "runway": rw}
                p_prev, t_prev = pid, t
        if len(schedule) != n:
            return None
        return schedule

    def pack_runway(order):
        """Given order of plane ids on a runway, schedule each as close to target as possible."""
        times = {}
        prev = None
        prev_t = None
        for pid in order:
            e, tar, l, _, _, _ = plane_info(pid)
            if prev is None:
                t = min(max(tar, e), l)
            else:
                t = max(tar, prev_t + float(sep_mat[prev - 1][pid - 1]))
                if t < e:
                    t = e
            if t > l + eps:
                return None
            times[pid] = t
            prev, prev_t = pid, t
        return times

    def insertion_cost_for_runway(runway_list, pid):
        """Best insertion position and time for pid into runway_list."""
        e, tar, l, _, _, _ = plane_info(pid)
        best = None
        m = len(runway_list)
        for pos in range(m + 1):
            lb = e
            ub = l
            if pos > 0:
                prev = runway_list[pos - 1]
                prev_t = schedule_tmp[prev]["landing_time"] if prev in schedule_tmp else None
            # We'll compute with local runway state separately in caller.
        return best

    def greedy_construct(order):
        runway_lists = [[] for _ in range(r)]
        # schedule values mirrored as we go
        schedule = {}

        for pid in order:
            e, tar, l, _, _, _ = plane_info(pid)
            best_choice = None  # (cost, runway, pos, t)
            for rw in range(r):
                lst = runway_lists[rw]
                m = len(lst)
                # Consider all insertion positions
                for pos in range(m + 1):
                    lb = e
                    ub = l
                    if pos > 0:
                        prev = lst[pos - 1]
                        lb = max(lb, schedule[prev]["landing_time"] + float(sep_mat[prev - 1][pid - 1]))
                    if pos < m:
                        nxt = lst[pos]
                        ub = min(ub, schedule[nxt]["landing_time"] - float(sep_mat[pid - 1][nxt - 1]))
                    if lb <= ub + eps:
                        t = min(max(tar, lb), ub)
                        c = penalty(pid, t)
                        # mild balancing: prefer less loaded runway, earlier insertion
                        score = (c, len(lst), abs(t - tar), rw, pos)
                        if best_choice is None or score < best_choice[0]:
                            best_choice = (score, rw, pos, t)
            if best_choice is None:
                return None
            _, rw, pos, t = best_choice
            runway_lists[rw].insert(pos, pid)
            schedule[pid] = {"landing_time": float(t), "runway": rw + 1}
        return schedule

    def make_order_variants():
        idxs = list(range(1, n + 1))
        _, _, _, _, _, _ = plane_info(1)
        targ = sorted(idxs, key=lambda i: (plane_info(i)[2], plane_info(i)[3] - plane_info(i)[1], i))
        tight = sorted(idxs, key=lambda i: (plane_info(i)[3] - plane_info(i)[1], plane_info(i)[2], i))
        early = sorted(idxs, key=lambda i: (plane_info(i)[1], plane_info(i)[2], i))
        app = sorted(idxs, key=lambda i: (plane_info(i)[0], plane_info(i)[2], i))
        variants = [targ, tight, early, app]
        base = targ[:]
        for k in range(min(6, max(1, n // 10 + 1))):
            arr = base[:]
            # shuffle lightly around target order
            for _ in range(min(n, 5 + k)):
                a = rng.randrange(n)
                b = rng.randrange(n)
                arr[a], arr[b] = arr[b], arr[a]
            arr.sort(key=lambda i: (plane_info(i)[2] + rng.uniform(-0.2, 0.2) * max(1.0, plane_info(i)[3] - plane_info(i)[1]), i))
            variants.append(arr)
        return variants

    def repair_via_target_repack(schedule):
        """Keep runway assignment; repack each runway by target order."""
        runway_to_planes = {rw: [] for rw in range(1, r + 1)}
        for pid, entry in schedule.items():
            runway_to_planes[int(entry["runway"])].append(pid)
        for rw in runway_to_planes:
            runway_to_planes[rw].sort(key=lambda i: (plane_info(i)[2], plane_info(i)[1], i))
        new_sched = {}
        for rw in range(1, r + 1):
            order = runway_to_planes[rw]
            prev = None
            prev_t = None
            for pid in order:
                e, tar, l, _, _, _ = plane_info(pid)
                if prev is None:
                    t = min(max(tar, e), l)
                else:
                    t = max(tar, prev_t + float(sep_mat[prev - 1][pid - 1]))
                    if t < e:
                        t = e
                if t > l + eps:
                    return None
                new_sched[pid] = {"landing_time": float(t), "runway": rw}
                prev, prev_t = pid, t
        return new_sched if len(new_sched) == n else None

    def try_tool_constructors():
        best = None
        for name in ("greedy_target_time_construct", "construct_by_appearance_order", "ilp_aircraft_landing"):
            if time_left() <= 0.05:
                break
            fn = tools.get(name)
            if fn is None:
                continue
            try:
                if name == "ilp_aircraft_landing":
                    sch = fn(time_limit_s=max(0.05, min(1.5, time_left() * 0.6)))
                else:
                    sch = fn()
                if sch is None:
                    continue
                if validate_sched(sch):
                    v = obj_sched(sch)
                    if best is None or v < best[0]:
                        best = (v, sch)
            except Exception:
                pass
        return None if best is None else best[1]

    best_schedule = None
    best_obj = float("inf")

    # 1) Try exact/assistant tools first
    if time_left() > 0.08:
        sch = try_tool_constructors()
        if sch is not None:
            best_schedule = sch
            best_obj = obj_sched(sch)

    # 2) Multi-start construction
    for order in make_order_variants():
        if time_left() <= 0.03:
            break
        sch = greedy_construct(order)
        if sch is None or not validate_sched(sch):
            continue
        v = obj_sched(sch)
        if v < best_obj - 1e-12:
            best_schedule, best_obj = sch, v

    # 3) If still none, attempt balanced runway seeding
    if best_schedule is None:
        order = sorted(range(1, n + 1), key=lambda i: (plane_info(i)[2], plane_info(i)[3] - plane_info(i)[1], i))
        runway_lists = [[] for _ in range(r)]
        for idx, pid in enumerate(order):
            runway_lists[idx % r].append(pid)
        # repack each runway by target order, then maybe repair by greedy local move
        sched = build_from_runway_lists(runway_lists)
        if sched is not None and validate_sched(sched):
            best_schedule = sched
            best_obj = obj_sched(sched)

    # 4) Local search: rerun on runway loads using swap / reassignment operators if available
    cur = best_schedule
    cur_obj = best_obj

    def maybe_update(candidate):
        nonlocal cur, cur_obj
        if candidate is None:
            return
        if not validate_sched(candidate):
            return
        v = obj_sched(candidate)
        if v + 1e-12 < cur_obj:
            cur, cur_obj = candidate, v

    # Use provided local search operators if available
    if cur is not None and time_left() > 0.03:
        sw = tools.get("apply_swap_landings")
        if sw is not None:
            try:
                cand = sw(cur, t_limit=max(0.01, min(1.0, time_left() * 0.45)))
                maybe_update(cand)
            except Exception:
                pass

    if cur is not None and time_left() > 0.03:
        rr = tools.get("apply_reassign_runway")
        if rr is not None:
            try:
                # targeted reassignment of "difficult" planes
                for _ in range(min(2, n)):
                    if time_left() <= 0.02:
                        break
                    difficult = sorted(
                        range(1, n + 1),
                        key=lambda i: (
                            abs(cur[i]["landing_time"] - plane_info(i)[2]),
                            -max(plane_info(i)[4], plane_info(i)[5]),
                            i,
                        ),
                        reverse=True,
                    )
                    improved = False
                    for pid in difficult[: min(n, 6)]:
                        current_rw = int(cur[pid]["runway"])
                        for new_rw in range(1, r + 1):
                            if new_rw == current_rw:
                                continue
                            try:
                                cand = rr(cur, plane=pid, runway=new_rw)
                            except Exception:
                                continue
                            if cand is not None and validate_sched(cand):
                                v = obj_sched(cand)
                                if v + 1e-12 < cur_obj:
                                    cur, cur_obj = cand, v
                                    improved = True
                                    break
                        if improved:
                            break
                    if not improved:
                        break
            except Exception:
                pass

    # 5) Simple custom hill-climbing over runway assignment, preserving order on each runway
    if cur is not None and time_left() > 0.04:
        # Try moving a plane to another runway, then repack only affected runways.
        for _ in range(3):
            if time_left() <= 0.02:
                break
            improved = False
            plane_order = list(range(1, n + 1))
            # prioritize high penalty / tight window planes
            plane_order.sort(
                key=lambda i: (
                    abs(cur[i]["landing_time"] - plane_info(i)[2]),
                    plane_info(i)[3] - plane_info(i)[1],
                    -max(plane_info(i)[4], plane_info(i)[5]),
                    i,
                ),
                reverse=True,
            )
            for pid in plane_order[: min(n, 10)]:
                if time_left() <= 0.02:
                    break
                current_rw = int(cur[pid]["runway"])
                # Build runway lists from current schedule
                runway_lists = {rw: [] for rw in range(1, r + 1)}
                for q in range(1, n + 1):
                    runway_lists[int(cur[q]["runway"])].append(q)
                for rw in range(1, r + 1):
                    if rw == current_rw:
                        continue
                    # move pid to this runway and repack both affected runways by target order
                    rl = {k: v[:] for k, v in runway_lists.items()}
                    rl[current_rw] = [x for x in rl[current_rw] if x != pid]
                    rl[rw].append(pid)
                    rl[current_rw].sort(key=lambda i: (plane_info(i)[2], plane_info(i)[1], i))
                    rl[rw].sort(key=lambda i: (plane_info(i)[2], plane_info(i)[1], i))
                    # repack only affected runways, keep others as-is from current schedule
                    new_sched = {q: dict(cur[q]) for q in range(1, n + 1) if int(cur[q]["runway"]) not in (current_rw, rw)}
                    ok = True
                    for rw2 in (current_rw, rw):
                        prev = None
                        prev_t = None
                        for q in rl[rw2]:
                            e, tar, l, _, _, _ = plane_info(q)
                            if prev is None:
                                t = min(max(tar, e), l)
                            else:
                                t = max(tar, prev_t + float(sep_mat[prev - 1][q - 1]))
                                if t < e:
                                    t = e
                            if t > l + eps:
                                ok = False
                                break
                            new_sched[q] = {"landing_time": float(t), "runway": rw2}
                            prev, prev_t = q, t
                        if not ok:
                            break
                    if ok and len(new_sched) == n:
                        cand = new_sched
                        v = obj_sched(cand)
                        if v + 1e-12 < cur_obj and validate_sched(cand):
                            cur, cur_obj = cand, v
                            improved = True
                            break
                if improved:
                    break
            if not improved:
                break

    if cur is None:
        # final fallback: trivial syntactically valid schedule
        sched = {}
        for i in range(1, n + 1):
            _, e, tar, l, _, _ = plane_info(i)
            t = min(max(tar, e), l)
            sched[i] = {"landing_time": float(t), "runway": 1 + ((i - 1) % max(1, r))}
        cur = sched
        if not validate_sched(cur):
            # absolute fallback: all on runway 1 at targets clipped (may be infeasible, but structured)
            cur = {i: {"landing_time": float(min(max(plane_info(i)[2], plane_info(i)[1]), plane_info(i)[3])), "runway": 1} for i in range(1, n + 1)}

    # Final safety: if current invalid, attempt a last greedy rescue by sequential runway packing.
    if not validate_sched(cur):
        order = sorted(range(1, n + 1), key=lambda i: (plane_info(i)[2], plane_info(i)[3] - plane_info(i)[1], i))
        rescued = None
        for variant in (order, order[::-1]):
            if time_left() <= 0.01:
                break
            sch = greedy_construct(variant)
            if sch is not None and validate_sched(sch):
                rescued = sch
                break
        if rescued is not None:
            cur = rescued

    return {"schedule": cur}