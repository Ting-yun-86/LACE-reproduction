import time
import math
import random


def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    start = time.time()
    deadline = start + max(0.0, float(time_limit_s) - 0.01)

    num_planes = int(instance["num_planes"])
    num_runways = int(instance["num_runways"])
    planes = instance["planes"]
    separation = instance["separation"]

    validate_schedule = tools.get("validate_schedule")
    penalty_of_schedule = tools.get("penalty_of_schedule")
    greedy_target_time_construct = tools.get("greedy_target_time_construct")
    construct_by_appearance_order = tools.get("construct_by_appearance_order")
    apply_swap_landings = tools.get("apply_swap_landings")
    apply_reassign_runway = tools.get("apply_reassign_runway")
    ilp_aircraft_landing = tools.get("ilp_aircraft_landing")
    is_feasible_tool = tools.get("is_feasible")

    rng = random.Random(0)

    def now():
        return time.time()

    def pd(i):
        p = planes[i - 1]
        return (
            float(p.get("appearance", p["earliest"])),
            float(p["earliest"]),
            float(p["target"]),
            float(p["latest"]),
            float(p["penalty_early"]),
            float(p["penalty_late"]),
        )

    def local_validate(schedule):
        if validate_schedule is not None:
            try:
                return validate_schedule(schedule)
            except Exception:
                return False, "validation exception"
        if not isinstance(schedule, dict) or len(schedule) != num_planes:
            return False, "bad schedule"
        for pid in range(1, num_planes + 1):
            if pid not in schedule:
                return False, f"missing {pid}"
            e = schedule[pid]
            if not isinstance(e, dict) or "landing_time" not in e or "runway" not in e:
                return False, f"bad entry {pid}"
            rr = int(e["runway"])
            if rr < 1 or rr > num_runways:
                return False, f"bad runway {pid}"
            lt = float(e["landing_time"])
            _, earliest, _, latest, _, _ = pd(pid)
            if lt < earliest - 1e-9 or lt > latest + 1e-9:
                return False, f"window {pid}"
        for i in range(1, num_planes + 1):
            li = float(schedule[i]["landing_time"])
            ri = int(schedule[i]["runway"])
            for j in range(i + 1, num_planes + 1):
                if int(schedule[j]["runway"]) != ri:
                    continue
                lj = float(schedule[j]["landing_time"])
                if li <= lj:
                    req = float(separation[i - 1][j - 1])
                    if lj - li < req - 1e-9:
                        return False, "sep"
                else:
                    req = float(separation[j - 1][i - 1])
                    if li - lj < req - 1e-9:
                        return False, "sep"
        return True, None

    def score(schedule):
        if penalty_of_schedule is not None:
            try:
                return float(penalty_of_schedule(schedule))
            except Exception:
                pass
        total = 0.0
        for i in range(1, num_planes + 1):
            lt = float(schedule[i]["landing_time"])
            _, _, target, _, pe, pl = pd(i)
            if lt < target:
                total += (target - lt) * pe
            elif lt > target:
                total += (lt - target) * pl
        return total

    def normalize_candidate(cand):
        if cand is None:
            return None
        if isinstance(cand, dict) and "schedule" in cand and isinstance(cand["schedule"], dict):
            return cand
        if isinstance(cand, dict) and len(cand) == num_planes:
            return {"schedule": cand}
        return None

    def feasible(sol):
        if sol is None:
            return False, "none"
        if is_feasible_tool is not None:
            try:
                ok, msg = is_feasible_tool(sol)
                return bool(ok), msg
            except Exception:
                pass
        return local_validate(sol)

    def greedy_order_construct(order):
        runway_loads = [[] for _ in range(num_runways + 1)]
        schedule = {}
        for pid in order:
            _, earliest, target, latest, pe, pl = pd(pid)
            best = None
            best_r = None
            best_t = None
            for r in range(1, num_runways + 1):
                lb = max(earliest, target)
                for qid, qtime in runway_loads[r]:
                    req = float(separation[qid - 1][pid - 1])
                    if qtime + req > lb:
                        lb = qtime + req
                if lb <= latest + 1e-12:
                    if lb < target:
                        pen = (target - lb) * pe
                    elif lb > target:
                        pen = (lb - target) * pl
                    else:
                        pen = 0.0
                    cand = (pen, lb, len(runway_loads[r]))
                    if best is None or cand < best:
                        best = cand
                        best_r = r
                        best_t = lb
            if best_r is None:
                return None
            schedule[pid] = {"landing_time": float(best_t), "runway": int(best_r)}
            runway_loads[best_r].append((pid, float(best_t)))
        return schedule

    def build_orders():
        ids = list(range(1, num_planes + 1))
        orders = []
        orders.append(sorted(ids, key=lambda i: (pd(i)[2], pd(i)[1], i)))
        orders.append(sorted(ids, key=lambda i: (pd(i)[0], pd(i)[2], i)))
        orders.append(sorted(ids, key=lambda i: ((pd(i)[3] - pd(i)[1]), pd(i)[2], i)))
        orders.append(sorted(ids, key=lambda i: (pd(i)[3], pd(i)[2], i)))
        orders.append(sorted(ids, key=lambda i: (-(pd(i)[4] + pd(i)[5]), pd(i)[2], i)))
        base = ids[:]
        for _ in range(3):
            tmp = base[:]
            rng.shuffle(tmp)
            orders.append(tmp)
        return orders

    def estimate_regime():
        n = num_planes
        r = num_runways
        width_sum = 0.0
        slack_sum = 0.0
        sep_ratio_sum = 0.0
        edge_cnt = 0
        for i in range(1, n + 1):
            _, e, t, l, _, _ = pd(i)
            width = max(0.0, l - e)
            width_sum += width
            slack_sum += min(t - e, l - t)
        sample = min(n, 25)
        idxs = list(range(1, sample + 1))
        for i in idxs:
            for j in idxs:
                if i == j:
                    continue
                req = float(separation[i - 1][j - 1])
                _, ei, ti, li, _, _ = pd(i)
                _, ej, tj, lj, _, _ = pd(j)
                avgw = max(1e-9, 0.5 * ((li - ei) + (lj - ej)))
                sep_ratio_sum += req / avgw
                edge_cnt += 1
        avg_width = width_sum / max(1, n)
        avg_slack = slack_sum / max(1, n)
        avg_sep_ratio = sep_ratio_sum / max(1, edge_cnt)
        runway_pressure = n / max(1, r)

        a_score = 0.0
        a_score += 1.5 * (avg_sep_ratio > 0.18)
        a_score += 1.0 * (avg_width < 0.35 * max(1.0, avg_slack + avg_width))
        a_score += 1.0 * (runway_pressure > 10)
        a_score += 0.8 * (n <= 45)
        a_score += 0.5 * (r <= 3)

        target_center_bias = 0.0
        for i in range(1, min(n, 20) + 1):
            _, e, t, l, _, _ = pd(i)
            if l > e:
                target_center_bias += abs((t - e) / (l - e) - 0.5)
        a_score += 0.5 * (target_center_bias / max(1, min(n, 20)) < 0.2)

        return a_score >= 2.2

    use_a = estimate_regime()

    def local_search(sol, time_budget, aggressive=False):
        if sol is None:
            return None
        best = sol
        best_val = score(best)
        rounds = 0
        max_rounds = 6 if aggressive else 4
        while now() < time_budget and rounds < max_rounds:
            improved = False
            if apply_swap_landings is not None and now() < time_budget:
                try:
                    cand = normalize_candidate(
                        apply_swap_landings(best, t_limit=max(0.01, min(1.25 if aggressive else 0.9, time_budget - now())))
                    )
                    if cand is not None:
                        ok, _ = feasible(cand)
                        if ok:
                            val = score(cand)
                            if val + 1e-12 < best_val:
                                best, best_val = cand, val
                                improved = True
                except Exception:
                    pass
            if apply_reassign_runway is not None and now() < time_budget and not improved:
                try:
                    sched = best["schedule"]
                    ranked = sorted(
                        range(1, num_planes + 1),
                        key=lambda i: abs(sched[i]["landing_time"] - planes[i - 1]["target"]),
                        reverse=True,
                    )
                    for pid in ranked[: min(num_planes, 10)]:
                        cur_rr = sched[pid]["runway"]
                        for rr in range(1, num_runways + 1):
                            if rr == cur_rr:
                                continue
                            cand = normalize_candidate(apply_reassign_runway(best, pid, rr))
                            if cand is None:
                                continue
                            ok, _ = feasible(cand)
                            if ok:
                                val = score(cand)
                                if val + 1e-12 < best_val:
                                    best, best_val = cand, val
                                    improved = True
                                    break
                        if improved or now() >= time_budget:
                            break
                except Exception:
                    pass
            if improved:
                rounds += 1
            else:
                break
        return best

    candidates = []

    def add_candidate(cand):
        cand = normalize_candidate(cand)
        if cand is None:
            return
        ok, _ = feasible(cand)
        if ok:
            candidates.append(cand)

    if use_a:
        if greedy_target_time_construct is not None and now() < deadline:
            try:
                add_candidate(greedy_target_time_construct())
            except Exception:
                pass
        if construct_by_appearance_order is not None and now() < deadline:
            try:
                add_candidate(construct_by_appearance_order())
            except Exception:
                pass
        for order in build_orders():
            if now() >= deadline:
                break
            cand = greedy_order_construct(order)
            if cand is not None:
                add_candidate({"schedule": cand})
    else:
        if greedy_target_time_construct is not None and now() < deadline:
            try:
                add_candidate(greedy_target_time_construct())
            except Exception:
                pass
        if construct_by_appearance_order is not None and now() < deadline:
            try:
                add_candidate(construct_by_appearance_order())
            except Exception:
                pass
        ids = list(range(1, num_planes + 1))
        for _ in range(10):
            if now() >= deadline:
                break
            order = ids[:]
            rng.shuffle(order)
            order.sort(key=lambda i: (planes[i - 1]["target"] + 0.05 * rng.random()))
            cand = greedy_order_construct(order)
            if cand is not None:
                add_candidate({"schedule": cand})

    if not candidates and ilp_aircraft_landing is not None and now() < deadline:
        try:
            add_candidate(ilp_aircraft_landing(time_limit_s=max(0.01, deadline - now())))
        except Exception:
            pass

    best = None
    best_val = math.inf
    for cand in candidates:
        if now() >= deadline:
            break
        val = score(cand)
        if val < best_val:
            best, best_val = cand, val

    if best is not None and now() < deadline:
        best = local_search(best, deadline, aggressive=use_a)

    # Repair phase: if the current best is somehow infeasible, keep trying
    # the available constructors / exact solver until we obtain a feasible schedule.
    if best is None or not feasible(best)[0]:
        repair_candidates = []

        for constructor in (greedy_target_time_construct, construct_by_appearance_order):
            if constructor is None or now() >= deadline:
                continue
            try:
                cand = normalize_candidate(constructor())
                if cand is not None and feasible(cand)[0]:
                    repair_candidates.append(cand)
            except Exception:
                pass

        for order in build_orders():
            if now() >= deadline:
                break
            cand = greedy_order_construct(order)
            if cand is not None:
                cand = {"schedule": cand}
                if feasible(cand)[0]:
                    repair_candidates.append(cand)

        if ilp_aircraft_landing is not None and now() < deadline and not repair_candidates:
            try:
                cand = normalize_candidate(ilp_aircraft_landing(time_limit_s=max(0.01, deadline - now())))
                if cand is not None and feasible(cand)[0]:
                    repair_candidates.append(cand)
            except Exception:
                pass

        if repair_candidates:
            best = min(repair_candidates, key=score)

    # Final fallback: if a candidate exists but is still infeasible, try one more
    # round of local repair on the best found schedule.
    if best is not None and not feasible(best)[0] and now() < deadline:
        try:
            repaired = local_search(best, deadline, aggressive=True)
            if repaired is not None and feasible(repaired)[0]:
                best = repaired
        except Exception:
            pass

    # Absolute last resort: return a syntactically correct schedule, but only if
    # we truly failed to find any feasible one. This should be rare.
    if best is None or not feasible(best)[0]:
        if ilp_aircraft_landing is not None and now() < deadline:
            try:
                cand = normalize_candidate(ilp_aircraft_landing(time_limit_s=max(0.01, deadline - now())))
                if cand is not None and feasible(cand)[0]:
                    best = cand
            except Exception:
                pass

    if best is None or not isinstance(best, dict) or "schedule" not in best:
        # Construct a minimal syntactically valid schedule to avoid runtime errors.
        sched = {i: {"landing_time": float(planes[i - 1]["earliest"]), "runway": 1} for i in range(1, num_planes + 1)}
        best = {"schedule": sched}

    # Ensure returned object is shaped correctly.
    if isinstance(best, dict) and "schedule" not in best and len(best) == num_planes:
        best = {"schedule": best}

    return best