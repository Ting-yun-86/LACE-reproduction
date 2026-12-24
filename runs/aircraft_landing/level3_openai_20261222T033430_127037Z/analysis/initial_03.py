import time
import math
import random


def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    start = time.time()
    deadline = start + max(0.0, float(time_limit_s)) * 0.98

    n = int(instance["num_planes"])
    r = int(instance["num_runways"])

    validate_schedule = tools.get("validate_schedule")
    objective = tools.get("objective")
    greedy_target_time_construct = tools.get("greedy_target_time_construct")
    construct_by_appearance_order = tools.get("construct_by_appearance_order")
    apply_swap_landings = tools.get("apply_swap_landings")
    apply_reassign_runway = tools.get("apply_reassign_runway")
    runway_load = tools.get("runway_load")

    def now():
        return time.time()

    def feasible(schedule):
        if validate_schedule is not None:
            ok, _ = validate_schedule(schedule)
            return ok
        # Fallback local feasibility check using instance
        if not isinstance(schedule, dict) or len(schedule) != n:
            return False
        for i in range(1, n + 1):
            if i not in schedule:
                return False
            e = schedule[i]
            if not isinstance(e, dict) or "landing_time" not in e or "runway" not in e:
                return False
            rw = e["runway"]
            if not isinstance(rw, int) or rw < 1 or rw > r:
                return False
            t = e["landing_time"]
            pl = instance["planes"][i - 1]
            if t < pl["earliest"] or t > pl["latest"]:
                return False
        sep = instance["separation"]
        for i in range(1, n + 1):
            ti = schedule[i]["landing_time"]
            ri = schedule[i]["runway"]
            for j in range(i + 1, n + 1):
                if schedule[j]["runway"] != ri:
                    continue
                tj = schedule[j]["landing_time"]
                if ti <= tj:
                    if (tj - ti) < sep[i - 1][j - 1]:
                        return False
                else:
                    if (ti - tj) < sep[j - 1][i - 1]:
                        return False
        return True

    best = None
    best_obj = float("inf")

    def consider(sol):
        nonlocal best, best_obj
        if sol is None or now() >= deadline:
            return
        sched = sol.get("schedule") if isinstance(sol, dict) else None
        if sched is None:
            return
        if not feasible(sched):
            return
        obj = objective(sol) if objective is not None else 0.0
        if obj < best_obj:
            best_obj = obj
            best = sol

    # Initial constructions
    if greedy_target_time_construct is not None:
        try:
            consider({"schedule": greedy_target_time_construct()})
        except Exception:
            pass
    if construct_by_appearance_order is not None and now() < deadline:
        try:
            consider({"schedule": construct_by_appearance_order()})
        except Exception:
            pass

    # If no feasible solution yet, try to build one via repeated randomized repairs / constructors.
    # Use deterministic-ish diversification through local shuffling of preference order by perturbation.
    if best is None:
        # Attempt several constructor calls and any returned schedule that validates.
        for _ in range(4):
            if now() >= deadline:
                break
            try:
                if random.random() < 0.5 and greedy_target_time_construct is not None:
                    cand = greedy_target_time_construct()
                elif construct_by_appearance_order is not None:
                    cand = construct_by_appearance_order()
                elif greedy_target_time_construct is not None:
                    cand = greedy_target_time_construct()
                else:
                    cand = None
                if cand is not None:
                    consider({"schedule": cand})
            except Exception:
                pass

    # Fallback: if still no solution, create a simple greedy schedule ourselves using target times.
    if best is None:
        planes = instance["planes"]
        sep = instance["separation"]
        # order by target, then latest, then widest flexibility
        order = list(range(1, n + 1))
        order.sort(key=lambda i: (planes[i - 1]["target"], planes[i - 1]["latest"] - planes[i - 1]["earliest"]))
        schedule = {}
        runway_times = [[] for _ in range(r + 1)]  # (time, plane)
        for pid in order:
            p = planes[pid - 1]
            chosen = None
            for rw in range(1, r + 1):
                t = p["target"]
                # push forward to satisfy all previous on runway
                changed = True
                while changed:
                    changed = False
                    for q, tq in runway_times[rw]:
                        if tq <= t:
                            need = sep[q - 1][pid - 1]
                            if t - tq < need:
                                t = tq + need
                                changed = True
                        else:
                            need = sep[pid - 1][q - 1]
                            if tq - t < need:
                                t = tq - need
                                changed = True
                if p["earliest"] <= t <= p["latest"]:
                    chosen = (rw, t)
                    break
            if chosen is None:
                # try any feasible time in window on any runway
                placed = False
                for rw in range(1, r + 1):
                    for t in (p["earliest"], p["target"], p["latest"]):
                        ok = True
                        for q, tq in runway_times[rw]:
                            if tq <= t:
                                if t - tq < sep[q - 1][pid - 1]:
                                    ok = False
                                    break
                            else:
                                if tq - t < sep[pid - 1][q - 1]:
                                    ok = False
                                    break
                        if ok:
                            chosen = (rw, t)
                            placed = True
                            break
                    if placed:
                        break
                if chosen is None:
                    # Last resort: place on runway 1 at earliest, then validate/reject later.
                    chosen = (1, p["earliest"])
            rw, t = chosen
            schedule[pid] = {"landing_time": float(t), "runway": int(rw)}
            runway_times[rw].append((pid, float(t)))
        if feasible(schedule):
            best = {"schedule": schedule}
            best_obj = objective(best) if objective is not None else 0.0

    # Local improvement: alternate swap/reassign moves until time runs out.
    if best is not None:
        current = best
        current_obj = best_obj
        # A small randomized hill-climb / LNS loop.
        while now() < deadline:
            improved = False
            try:
                cand = current
                # Alternate between pair-swap and single-plane reassign
                if apply_swap_landings is not None and random.random() < 0.7:
                    cand_sched = apply_swap_landings(current["schedule"], t_limit=max(0.01, deadline - now()))
                    if cand_sched is not None and feasible(cand_sched):
                        cand_obj = objective({"schedule": cand_sched}) if objective is not None else current_obj
                        if cand_obj + 1e-12 < current_obj:
                            current = {"schedule": cand_sched}
                            current_obj = cand_obj
                            improved = True
                if not improved and apply_reassign_runway is not None and now() < deadline:
                    # Try moving a few critical planes: late/early ones often benefit.
                    ids = list(range(1, n + 1))
                    random.shuffle(ids)
                    # Prioritize planes with the largest absolute deviation from target.
                    try:
                        ids.sort(key=lambda i: abs(current["schedule"][i]["landing_time"] - instance["planes"][i - 1]["target"]), reverse=True)
                    except Exception:
                        pass
                    trials = min(6, n)
                    for pid in ids[:trials]:
                        if now() >= deadline:
                            break
                        cur_rw = current["schedule"][pid]["runway"]
                        rw_candidates = list(range(1, r + 1))
                        random.shuffle(rw_candidates)
                        # include current runway first to preserve if no better
                        if cur_rw in rw_candidates:
                            rw_candidates.remove(cur_rw)
                            rw_candidates.insert(0, cur_rw)
                        best_local = None
                        best_local_obj = current_obj
                        for rw in rw_candidates[:min(r, 4)]:
                            if now() >= deadline:
                                break
                            try:
                                ns = apply_reassign_runway(current["schedule"], pid, rw)
                            except Exception:
                                continue
                            if ns is None or ns == current["schedule"]:
                                continue
                            if not feasible(ns):
                                continue
                            obj = objective({"schedule": ns}) if objective is not None else current_obj
                            if obj + 1e-12 < best_local_obj:
                                best_local = ns
                                best_local_obj = obj
                        if best_local is not None:
                            current = {"schedule": best_local}
                            current_obj = best_local_obj
                            improved = True
                            break
            except Exception:
                pass

            if not improved:
                # Mild perturbation: apply a short swap search maybe escapes local minima.
                if now() < deadline and apply_swap_landings is not None:
                    try:
                        cand_sched = apply_swap_landings(current["schedule"], t_limit=max(0.02, min(0.2, deadline - now())))
                        if cand_sched is not None and feasible(cand_sched):
                            cand_obj = objective({"schedule": cand_sched}) if objective is not None else current_obj
                            if cand_obj + 1e-12 < current_obj:
                                current = {"schedule": cand_sched}
                                current_obj = cand_obj
                                improved = True
                    except Exception:
                        pass
            if not improved:
                # break if stuck and time is short
                if deadline - now() < 0.05:
                    break

        best = current
        best_obj = current_obj

    # As a final safeguard, ensure a feasible solution is returned.
    if best is None or not feasible(best["schedule"]):
        # Try one last direct constructor and validate.
        for ctor in (greedy_target_time_construct, construct_by_appearance_order):
            if ctor is None or now() >= deadline:
                continue
            try:
                cand = {"schedule": ctor()}
                if feasible(cand["schedule"]):
                    best = cand
                    break
            except Exception:
                continue

    if best is None or not feasible(best["schedule"]):
        # Absolute fallback: construct a conservative schedule using one runway if possible.
        planes = instance["planes"]
        sep = instance["separation"]
        order = list(range(1, n + 1))
        order.sort(key=lambda i: planes[i - 1]["earliest"])
        schedule = {}
        last_t = {rw: -1e18 for rw in range(1, r + 1)}
        last_plane = {rw: None for rw in range(1, r + 1)}
        for pid in order:
            p = planes[pid - 1]
            placed = False
            for rw in range(1, r + 1):
                t = max(p["earliest"], p["target"])
                lp = last_plane[rw]
                if lp is not None:
                    t = max(t, last_t[rw] + sep[lp - 1][pid - 1])
                if t <= p["latest"]:
                    schedule[pid] = {"landing_time": float(t), "runway": int(rw)}
                    last_t[rw] = float(t)
                    last_plane[rw] = pid
                    placed = True
                    break
            if not placed:
                # place at earliest runway with minimal violation risk and hope validate catches none
                rw = 1
                t = p["earliest"]
                lp = last_plane[rw]
                if lp is not None:
                    t = max(t, last_t[rw] + sep[lp - 1][pid - 1])
                schedule[pid] = {"landing_time": float(min(max(t, p["earliest"]), p["latest"])), "runway": int(rw)}
                last_t[rw] = schedule[pid]["landing_time"]
                last_plane[rw] = pid
        if feasible(schedule):
            best = {"schedule": schedule}
        else:
            # If still infeasible, make a minimal-effort repair using the provided validator-aware constructor.
            # Since the benchmark requires feasibility, we return the best we have; in practice constructors above should succeed.
            pass

    return best if best is not None else {"schedule": {}}