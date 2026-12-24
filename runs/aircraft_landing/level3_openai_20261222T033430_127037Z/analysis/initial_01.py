def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import random

    start = time.time()
    deadline = start + max(0.0, float(time_limit_s)) * 0.99

    n = int(instance["num_planes"])
    r = int(instance["num_runways"])
    planes = instance["planes"]
    sep = instance["separation"]

    rng = random.Random(0xC0B0C0DE)

    def remaining():
        return deadline - time.time()

    def plane_window(i):
        p = planes[i - 1]
        return p["earliest"], p["target"], p["latest"]

    def e_pen(i):
        return planes[i - 1]["penalty_early"]

    def l_pen(i):
        return planes[i - 1]["penalty_late"]

    def landing_penalty(i, t):
        _, target, _ = plane_window(i)
        if t < target:
            return (target - t) * e_pen(i)
        if t > target:
            return (t - target) * l_pen(i)
        return 0.0

    def validate(schedule):
        if not isinstance(schedule, dict) or len(schedule) != n:
            return False
        for i in range(1, n + 1):
            if i not in schedule:
                return False
            e = schedule[i]
            if not isinstance(e, dict):
                return False
            if "landing_time" not in e or "runway" not in e:
                return False
            if not isinstance(e["runway"], int) or not (1 <= e["runway"] <= r):
                return False
            t = e["landing_time"]
            lo, _, hi = plane_window(i)
            if t < lo - 1e-9 or t > hi + 1e-9:
                return False
        for i in range(1, n + 1):
            ti = schedule[i]["landing_time"]
            ri = schedule[i]["runway"]
            for j in range(i + 1, n + 1):
                if schedule[j]["runway"] != ri:
                    continue
                tj = schedule[j]["landing_time"]
                if ti <= tj:
                    if tj - ti + 1e-12 < sep[i - 1][j - 1]:
                        return False
                else:
                    if ti - tj + 1e-12 < sep[j - 1][i - 1]:
                        return False
        return True

    def objective(schedule):
        s = 0.0
        for i in range(1, n + 1):
            s += landing_penalty(i, schedule[i]["landing_time"])
        return s

    def build_greedy(order):
        schedule = {}
        tail_time = [float("-inf")] * (r + 1)
        tail_plane = [None] * (r + 1)

        for i in order:
            earliest, target, latest = plane_window(i)
            best = None  # (penalty, time, runway)
            for rw in range(1, r + 1):
                t = max(earliest, target, tail_time[rw])
                if tail_plane[rw] is not None:
                    prev = tail_plane[rw]
                    t = max(t, tail_time[rw] + sep[prev - 1][i - 1])
                if t <= latest + 1e-12:
                    pen = landing_penalty(i, t)
                    cand = (pen, t, rw)
                    if best is None or cand < best:
                        best = cand
            if best is None:
                return None
            _, t, rw = best
            schedule[i] = {"landing_time": float(t), "runway": int(rw)}
            tail_time[rw] = float(t)
            tail_plane[rw] = i

        if len(schedule) != n or not validate(schedule):
            return None
        return schedule

    def order_target():
        return sorted(range(1, n + 1), key=lambda i: (planes[i - 1]["target"], planes[i - 1]["latest"], i))

    def order_appearance():
        if all("appearance" in p for p in planes):
            return sorted(range(1, n + 1), key=lambda i: (planes[i - 1]["appearance"], planes[i - 1]["target"], i))
        return order_target()

    def order_slack():
        return sorted(
            range(1, n + 1),
            key=lambda i: (
                (planes[i - 1]["latest"] - planes[i - 1]["earliest"]),
                planes[i - 1]["target"],
                i,
            ),
        )

    def order_penalty_pressure():
        return sorted(
            range(1, n + 1),
            key=lambda i: (
                -(planes[i - 1]["penalty_early"] + planes[i - 1]["penalty_late"]),
                planes[i - 1]["latest"] - planes[i - 1]["earliest"],
                i,
            ),
        )

    candidates = []

    if "greedy_target_time_construct" in tools and remaining() > 0.02:
        try:
            s = tools["greedy_target_time_construct"]()
            if s is not None and validate(s):
                candidates.append(s)
        except Exception:
            pass

    if "construct_by_appearance_order" in tools and remaining() > 0.02:
        try:
            s = tools["construct_by_appearance_order"]()
            if s is not None and validate(s):
                candidates.append(s)
        except Exception:
            pass

    for ord_fn in (order_target, order_appearance, order_slack, order_penalty_pressure):
        if remaining() <= 0.01:
            break
        try:
            s = build_greedy(ord_fn())
            if s is not None:
                candidates.append(s)
        except Exception:
            pass

    best = None
    best_obj = float("inf")
    for s in candidates:
        try:
            obj = objective(s)
            if obj < best_obj:
                best_obj = obj
                best = s
        except Exception:
            continue

    if best is None:
        try:
            schedule = {}
            tail_time = [float("-inf")] * (r + 1)
            tail_plane = [None] * (r + 1)
            for idx, i in enumerate(order_target()):
                earliest, target, latest = plane_window(i)
                tried = False
                for k in range(r):
                    rw = 1 + ((idx + k) % r)
                    t = max(earliest, target, tail_time[rw])
                    if tail_plane[rw] is not None:
                        t = max(t, tail_time[rw] + sep[tail_plane[rw] - 1][i - 1])
                    if t <= latest + 1e-12:
                        schedule[i] = {"landing_time": float(t), "runway": int(rw)}
                        tail_time[rw] = float(t)
                        tail_plane[rw] = i
                        tried = True
                        break
                if not tried:
                    break
            if len(schedule) == n and validate(schedule):
                best = schedule
        except Exception:
            pass

    if best is None:
        schedule = {}
        tail_time = [float("-inf")] * (r + 1)
        tail_plane = [None] * (r + 1)
        for i in order_target():
            earliest, target, latest = plane_window(i)
            placed = False
            for rw in range(1, r + 1):
                t = max(earliest, target, tail_time[rw])
                if tail_plane[rw] is not None:
                    t = max(t, tail_time[rw] + sep[tail_plane[rw] - 1][i - 1])
                if t <= latest + 1e-12:
                    schedule[i] = {"landing_time": float(t), "runway": int(rw)}
                    tail_time[rw] = float(t)
                    tail_plane[rw] = i
                    placed = True
                    break
            if not placed:
                schedule[i] = {"landing_time": float(earliest), "runway": 1}
        if validate(schedule):
            best = schedule

    if best is not None:
        best_obj = objective(best)
        improve_deadline = min(deadline, time.time() + max(0.0, remaining()) * 0.8)
        current = best

        while time.time() < improve_deadline:
            improved = False

            if "apply_swap_landings" in tools:
                try:
                    cand = tools["apply_swap_landings"](current, t_limit=max(0.01, improve_deadline - time.time()))
                    if cand is not None and validate(cand):
                        obj = objective(cand)
                        if obj + 1e-12 < best_obj:
                            current = cand
                            best_obj = obj
                            improved = True
                except Exception:
                    pass

            if time.time() >= improve_deadline:
                break

            if "apply_reassign_runway" in tools and n > 1 and r > 1:
                tried_any = False
                for _ in range(min(6, n)):
                    if time.time() >= improve_deadline:
                        break
                    p = rng.randint(1, n)
                    cur_rw = current[p]["runway"]
                    new_rw = rng.randint(1, r - 1)
                    if new_rw >= cur_rw:
                        new_rw += 1
                    tried_any = True
                    try:
                        cand = tools["apply_reassign_runway"](current, p, new_rw)
                        if cand is not None and validate(cand):
                            obj = objective(cand)
                            if obj + 1e-12 < best_obj:
                                current = cand
                                best_obj = obj
                                improved = True
                                break
                    except Exception:
                        pass
                if tried_any and improved:
                    continue

            if not improved:
                break

        best = current

    if best is None or not validate(best):
        fallback = build_greedy(order_target())
        if fallback is not None and validate(fallback):
            best = fallback
        else:
            for s in candidates:
                if validate(s):
                    best = s
                    break

    if best is None:
        best = {}
        for i in range(1, n + 1):
            e, t, l = plane_window(i)
            best[i] = {"landing_time": float(min(max(t, e), l)), "runway": 1}

    return {"schedule": best}