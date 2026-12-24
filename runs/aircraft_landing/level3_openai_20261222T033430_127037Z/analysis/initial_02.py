import time
import math
import random


def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    start = time.time()
    deadline = start + max(0.01, float(time_limit_s) * 0.98)

    n = int(instance["num_planes"])
    r = int(instance["num_runways"])
    planes = instance["planes"]

    # Small safety helpers
    def now():
        return time.time()

    def remaining():
        return deadline - time.time()

    def plane_info(i):  # 1-indexed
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
        e, tar, l, pe, pl, _ = plane_info(i)
        if t < tar:
            return (tar - t) * pe
        if t > tar:
            return (t - tar) * pl
        return 0.0

    def choose_best_time_on_runway(i, runway_load):
        """
        runway_load: list of tuples (plane_id, landing_time) sorted by landing_time
        Returns best feasible landing time if appended at the end of this runway,
        or None if impossible.
        """
        e, tar, l, _, _, _ = plane_info(i)
        if not runway_load:
            t = min(max(tar, e), l)
            return t
        prev_id, prev_t = runway_load[-1]
        req = float(instance["separation"][prev_id - 1][i - 1])
        t = max(e, prev_t + req)
        if t > l:
            return None
        return min(max(t, e), l)

    def build_schedule_from_order(order):
        # Greedy append-only packing across runways.
        loads = {rr: [] for rr in range(1, r + 1)}
        schedule = {}
        for i in order:
            if now() >= deadline:
                break
            e, tar, l, pe, pl, _ = plane_info(i)
            candidates = []
            for rr in range(1, r + 1):
                t = choose_best_time_on_runway(i, loads[rr])
                if t is not None:
                    candidates.append((penalty(i, t), abs(t - tar), t, rr))
            if not candidates:
                # Fallback: place on runway with least violation risk (still may be infeasible).
                # Try by minimizing earliest overflow.
                best = None
                for rr in range(1, r + 1):
                    if not loads[rr]:
                        t = max(e, min(tar, l))
                        score = (0 if t <= l else 1, abs(t - tar), t)
                    else:
                        prev_id, prev_t = loads[rr][-1]
                        req = float(instance["separation"][prev_id - 1][i - 1])
                        t = max(e, prev_t + req)
                        score = (0 if t <= l else 1, abs(t - tar), t)
                    cand = (score, rr, t)
                    if best is None or cand < best:
                        best = cand
                if best is None:
                    continue
                _, rr, t = best
            else:
                candidates.sort()
                _, _, t, rr = candidates[0]
            schedule[i] = {"landing_time": float(t), "runway": int(rr)}
            loads[rr].append((i, float(t)))
        return {"schedule": schedule}

    def repair_and_score(schedule):
        # Return feasible schedule if possible, else None.
        valid_fn = tools.get("validate_schedule")
        if valid_fn is not None:
            ok, _ = valid_fn(schedule)
            if not ok:
                return None
        else:
            feas_fn = tools.get("is_feasible")
            if feas_fn is not None:
                ok, _ = feas_fn({"schedule": schedule})
                if not ok:
                    return None
        return schedule

    # Construct several candidate orders.
    flex = []
    for i in range(1, n + 1):
        e, tar, l, pe, pl, app = plane_info(i)
        width = l - e
        urgency = width
        flex.append((urgency, l, abs(tar - e), abs(l - tar), app, i))
    order_target = [i for *_, i in sorted(flex, key=lambda x: (x[0], x[1], x[2], x[3], x[4]))]
    order_appearance = [i for *_, i in sorted(flex, key=lambda x: (x[4], x[0], x[1], x[2]))]
    order_latest = [i for *_, i in sorted(flex, key=lambda x: (x[1], x[0], x[2]))]
    order_target_rev = list(reversed(order_target))
    random_order = order_target[:]
    random.Random(0).shuffle(random_order)

    candidates = []
    for order in (order_target, order_appearance, order_latest, order_target_rev, random_order):
        if now() >= deadline:
            break
        sch = build_schedule_from_order(order)
        sch = repair_and_score(sch["schedule"])
        if sch is not None:
            candidates.append(sch)

    best = None
    best_obj = float("inf")

    obj_fn = tools.get("objective")
    if obj_fn is None:
        obj_fn = tools.get("penalty_of_schedule")

    for sch in candidates:
        if now() >= deadline:
            break
        try:
            obj = obj_fn(sch) if obj_fn is not None else 0.0
        except Exception:
            obj = float("inf")
        if obj < best_obj:
            best_obj = obj
            best = sch

    # Try portfolio helpers if we don't yet have a feasible solution.
    if best is None:
        for helper_name in ("greedy_target_time_construct", "construct_by_appearance_order", "ilp_aircraft_landing"):
            if now() >= deadline:
                break
            fn = tools.get(helper_name)
            if fn is None:
                continue
            try:
                if helper_name == "ilp_aircraft_landing":
                    sch = fn(max(0.01, remaining()))
                else:
                    sch = fn()
                if sch is None:
                    continue
                sch = repair_and_score(sch)
                if sch is None:
                    continue
                try:
                    obj = obj_fn(sch) if obj_fn is not None else 0.0
                except Exception:
                    obj = float("inf")
                if obj < best_obj:
                    best_obj = obj
                    best = sch
            except Exception:
                continue

    # Local improvement if time remains.
    if best is not None and remaining() > 0.05:
        try:
            ls_fn = tools.get("apply_swap_landings")
            if ls_fn is not None:
                improved = ls_fn(best, t_limit=min(remaining(), 1.5))
                if improved is not None:
                    ok = True
                    if tools.get("validate_schedule") is not None:
                        ok, _ = tools["validate_schedule"](improved)
                    else:
                        ok, _ = tools["is_feasible"]({"schedule": improved})
                    if ok:
                        try:
                            obj = obj_fn(improved) if obj_fn is not None else 0.0
                        except Exception:
                            obj = float("inf")
                        if obj < best_obj:
                            best = improved
                            best_obj = obj
        except Exception:
            pass

    # Final fallback: if still no feasible solution, try a very conservative schedule
    # by assigning each plane to a separate runway modulo R with target times clamped.
    if best is None:
        schedule = {}
        runway_last = {rr: [] for rr in range(1, r + 1)}
        order = order_target
        for idx, i in enumerate(order):
            e, tar, l, pe, pl, _ = plane_info(i)
            rr = (idx % r) + 1
            if runway_last[rr]:
                prev_id, prev_t = runway_last[rr][-1]
                req = float(instance["separation"][prev_id - 1][i - 1])
                t = max(e, prev_t + req)
            else:
                t = max(e, tar)
            t = min(max(t, e), l)
            schedule[i] = {"landing_time": float(t), "runway": int(rr)}
            runway_last[rr].append((i, float(t)))
        if repair_and_score(schedule) is not None:
            best = schedule

    # Absolute last resort: return something that at least has the right shape.
    # If infeasible, the benchmark will reject it, but we try hard to avoid this.
    if best is None:
        schedule = {}
        for i in range(1, n + 1):
            e, tar, l, _, _, _ = plane_info(i)
            schedule[i] = {"landing_time": float(min(max(tar, e), l)), "runway": 1}
        best = schedule

    return {"schedule": best}