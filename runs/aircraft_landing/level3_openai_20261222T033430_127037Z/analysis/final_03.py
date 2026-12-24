def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import random
    import math

    start = time.time()
    deadline = start + max(0.0, float(time_limit_s)) * 0.985

    n = int(instance["num_planes"])
    r = int(instance["num_runways"])
    planes = instance["planes"]
    sep = instance["separation"]

    rng = random.Random(0xA57A11)

    def now():
        return time.time()

    def remaining():
        return deadline - time.time()

    def pinfo(i):
        p = planes[i - 1]
        return (
            float(p["earliest"]),
            float(p["target"]),
            float(p["latest"]),
            float(p["penalty_early"]),
            float(p["penalty_late"]),
            float(p.get("appearance", p["earliest"])),
        )

    def penalty(i, t):
        e, tar, l, pe, pl, _ = pinfo(i)
        if t < tar:
            return (tar - t) * pe
        if t > tar:
            return (t - tar) * pl
        return 0.0

    def schedule_obj(sch):
        total = 0.0
        for i in range(1, n + 1):
            total += penalty(i, sch[i]["landing_time"])
        return total

    def validate(sch):
        if not isinstance(sch, dict) or len(sch) != n:
            return False
        for i in range(1, n + 1):
            if i not in sch:
                return False
            e = sch[i]
            if not isinstance(e, dict):
                return False
            if "landing_time" not in e or "runway" not in e:
                return False
            rw = e["runway"]
            if not isinstance(rw, int) or rw < 1 or rw > r:
                return False
            t = e["landing_time"]
            lo, _, hi, _, _, _ = pinfo(i)
            if t < lo - 1e-9 or t > hi + 1e-9:
                return False
        for i in range(1, n + 1):
            ti = sch[i]["landing_time"]
            ri = sch[i]["runway"]
            for j in range(i + 1, n + 1):
                if sch[j]["runway"] != ri:
                    continue
                tj = sch[j]["landing_time"]
                if ti <= tj:
                    if tj - ti + 1e-12 < sep[i - 1][j - 1]:
                        return False
                else:
                    if ti - tj + 1e-12 < sep[j - 1][i - 1]:
                        return False
        return True

    def greedy_construct(order):
        """
        Append-only packing by runway.
        For each runway, the next plane is placed after the last plane on that runway.
        This guarantees feasibility on that runway sequence.
        """
        last_plane = [None] * (r + 1)
        last_time = [float("-inf")] * (r + 1)
        sch = {}

        for i in order:
            if now() >= deadline:
                return None
            lo, tar, hi, _, _, _ = pinfo(i)
            best = None  # (objective, time, runway)
            for rw in range(1, r + 1):
                t = max(lo, tar)
                if last_plane[rw] is not None:
                    prev = last_plane[rw]
                    t = max(t, last_time[rw] + float(sep[prev - 1][i - 1]))
                if t <= hi + 1e-12:
                    cand = (penalty(i, t), abs(t - tar), t, rw)
                    if best is None or cand < best:
                        best = cand
            if best is None:
                return None
            _, _, t, rw = best
            sch[i] = {"landing_time": float(t), "runway": int(rw)}
            last_plane[rw] = i
            last_time[rw] = float(t)

        return sch if len(sch) == n and validate(sch) else None

    def orderings():
        arr = list(range(1, n + 1))
        # Criticality measures
        crit = []
        for i in arr:
            lo, tar, hi, pe, pl, app = pinfo(i)
            width = hi - lo
            urgency = width
            slope = pe + pl
            target_skew = abs(tar - (lo + hi) * 0.5)
            crit.append((i, width, slope, target_skew, app, lo, tar, hi))
        orders = []

        orders.append(sorted(arr, key=lambda i: (pinfo(i)[1], pinfo(i)[2], i)))  # target, latest
        orders.append(sorted(arr, key=lambda i: (pinfo(i)[2], pinfo(i)[0], i)))  # latest first
        orders.append(sorted(arr, key=lambda i: (pinfo(i)[0], pinfo(i)[1], i)))  # earliest first
        orders.append(sorted(arr, key=lambda i: (pinfo(i)[5], pinfo(i)[1], i)))  # appearance
        orders.append(sorted(arr, key=lambda i: (-(pinfo(i)[3] + pinfo(i)[4]), pinfo(i)[2] - pinfo(i)[0], i)))  # penalty pressure
        orders.append(sorted(arr, key=lambda i: ((pinfo(i)[2] - pinfo(i)[0]), pinfo(i)[1], i)))  # slack
        orders.append(sorted(arr, key=lambda i: (abs(pinfo(i)[1] - (pinfo(i)[0] + pinfo(i)[2]) * 0.5), pinfo(i)[2], i)))
        # A randomized tie-breaker order
        tmp = arr[:]
        rng.shuffle(tmp)
        orders.append(tmp)
        return orders

    def try_tool(name, *args, **kwargs):
        fn = tools.get(name)
        if fn is None:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception:
            return None

    candidates = []

    # Portfolio: use built-in constructors if available.
    if remaining() > 0.02:
        s = try_tool("greedy_target_time_construct")
        if isinstance(s, dict) and validate(s):
            candidates.append(s)
    if remaining() > 0.02:
        s = try_tool("construct_by_appearance_order")
        if isinstance(s, dict) and validate(s):
            candidates.append(s)

    # Own greedy portfolio.
    for order in orderings():
        if remaining() <= 0.01:
            break
        s = greedy_construct(order)
        if s is not None:
            candidates.append(s)

    # Small-instance exact solver if affordable.
    if n <= 45 and remaining() > 0.4:
        tlim = max(0.05, min(remaining() * 0.5, 3.0))
        s = try_tool("ilp_aircraft_landing", tlim)
        if isinstance(s, dict) and validate(s):
            candidates.append(s)

    # If none feasible, attempt a simple fallback with target order and runway round-robin.
    if not candidates:
        order = sorted(range(1, n + 1), key=lambda i: (pinfo(i)[1], pinfo(i)[2], i))
        sch = {}
        last_plane = [None] * (r + 1)
        last_time = [float("-inf")] * (r + 1)
        for idx, i in enumerate(order):
            lo, tar, hi, _, _, _ = pinfo(i)
            placed = False
            for k in range(r):
                rw = 1 + ((idx + k) % r)
                t = max(lo, tar)
                if last_plane[rw] is not None:
                    prev = last_plane[rw]
                    t = max(t, last_time[rw] + float(sep[prev - 1][i - 1]))
                if t <= hi + 1e-12:
                    sch[i] = {"landing_time": float(t), "runway": int(rw)}
                    last_plane[rw] = i
                    last_time[rw] = float(t)
                    placed = True
                    break
            if not placed:
                # Still return something in the correct shape; will likely be infeasible, but try hard.
                rw = 1
                t = min(max(tar, lo), hi)
                sch[i] = {"landing_time": float(t), "runway": int(rw)}
        if validate(sch):
            candidates.append(sch)

    best = None
    best_obj = float("inf")
    for s in candidates:
        if now() >= deadline:
            break
        try:
            obj = schedule_obj(s)
        except Exception:
            continue
        if obj < best_obj:
            best_obj = obj
            best = s

    if best is None:
        # Final deterministic fallback: clamp targets to windows, runway 1.
        sch = {}
        for i in range(1, n + 1):
            lo, tar, hi, _, _, _ = pinfo(i)
            sch[i] = {"landing_time": float(min(max(tar, lo), hi)), "runway": 1}
        best = sch
        best_obj = schedule_obj(best) if validate(best) else float("inf")

    # Local search: alternating swap/reassign operators from tools, with randomized restarts.
    # Keep only strict improvements.
    current = best
    current_obj = best_obj
    ls_end = min(deadline, now() + max(0.0, remaining()) * 0.85)

    def feasible_and_obj(s):
        if s is None:
            return None, None
        try:
            if not validate(s):
                return None, None
            return s, schedule_obj(s)
        except Exception:
            return None, None

    while now() < ls_end:
        improved = False
        rem = ls_end - now()

        # Try built-in swap local search.
        if rem > 0.03 and "apply_swap_landings" in tools:
            try:
                cand = tools["apply_swap_landings"](current, t_limit=max(0.01, rem * 0.7))
                cand, obj = feasible_and_obj(cand)
                if cand is not None and obj + 1e-12 < current_obj:
                    current, current_obj = cand, obj
                    improved = True
                    continue
            except Exception:
                pass

        # Targeted reassignments: try moving a few random planes to other runways.
        if rem > 0.03 and "apply_reassign_runway" in tools and r > 1:
            trial_planes = list(range(1, n + 1))
            rng.shuffle(trial_planes)
            trial_planes = trial_planes[: min(7, n)]
            for p in trial_planes:
                if now() >= ls_end:
                    break
                cur_rw = current[p]["runway"]
                runways = list(range(1, r + 1))
                rng.shuffle(runways)
                for rw in runways:
                    if rw == cur_rw:
                        continue
                    try:
                        cand = tools["apply_reassign_runway"](current, p, rw)
                    except Exception:
                        continue
                    cand, obj = feasible_and_obj(cand)
                    if cand is not None and obj + 1e-12 < current_obj:
                        current, current_obj = cand, obj
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue

        # As a fallback, re-run our greedy with a slightly perturbed order.
        if rem > 0.02:
            base = sorted(range(1, n + 1), key=lambda i: (pinfo(i)[1], pinfo(i)[2], i))
            # Perturb by swapping a few adjacent elements.
            for _ in range(min(4, max(1, n // 10))):
                if len(base) >= 2:
                    a = rng.randrange(len(base) - 1)
                    base[a], base[a + 1] = base[a + 1], base[a]
            cand = greedy_construct(base)
            cand, obj = feasible_and_obj(cand)
            if cand is not None and obj + 1e-12 < current_obj:
                current, current_obj = cand, obj
                improved = True
                continue

        if not improved:
            break

    # Final sanity: if current somehow invalid, choose the best valid candidate from portfolio.
    if not validate(current):
        valid_best = None
        valid_obj = float("inf")
        for s in candidates:
            if validate(s):
                obj = schedule_obj(s)
                if obj < valid_obj:
                    valid_obj = obj
                    valid_best = s
        if valid_best is not None:
            current = valid_best
        else:
            # Guaranteed-shape fallback.
            sch = {}
            for i in range(1, n + 1):
                lo, tar, hi, _, _, _ = pinfo(i)
                sch[i] = {"landing_time": float(min(max(tar, lo), hi)), "runway": 1}
            current = sch

    return {"schedule": current}