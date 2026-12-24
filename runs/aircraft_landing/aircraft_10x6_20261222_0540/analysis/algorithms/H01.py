import time
import math
import random

def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    start = time.time()
    deadline = start + max(0.0, float(time_limit_s) - 0.01)

    num_planes = int(instance["num_planes"])
    num_runways = int(instance["num_runways"])
    planes = instance["planes"]

    # Optional tools
    validate_schedule = tools.get("validate_schedule")
    penalty_of_schedule = tools.get("penalty_of_schedule")
    greedy_target_time_construct = tools.get("greedy_target_time_construct")
    construct_by_appearance_order = tools.get("construct_by_appearance_order")
    apply_swap_landings = tools.get("apply_swap_landings")
    apply_reassign_runway = tools.get("apply_reassign_runway")
    ilp_aircraft_landing = tools.get("ilp_aircraft_landing")

    rng = random.Random(0)

    def now():
        return time.time()

    def plane_data(i):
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
            ok, msg = validate_schedule(schedule)
            return ok, msg
        # Minimal fallback validation
        if not isinstance(schedule, dict) or len(schedule) != num_planes:
            return False, "bad schedule"
        for pid in range(1, num_planes + 1):
            if pid not in schedule:
                return False, f"missing {pid}"
            e = schedule[pid]
            if not isinstance(e, dict) or "landing_time" not in e or "runway" not in e:
                return False, f"bad entry {pid}"
            if not (1 <= int(e["runway"]) <= num_runways):
                return False, f"bad runway {pid}"
            lt = float(e["landing_time"])
            _, earliest, _, latest, _, _ = plane_data(pid)
            if lt < earliest - 1e-9 or lt > latest + 1e-9:
                return False, f"window {pid}"
        # Separation
        for i in range(1, num_planes + 1):
            li = float(schedule[i]["landing_time"])
            ri = int(schedule[i]["runway"])
            for j in range(i + 1, num_planes + 1):
                if int(schedule[j]["runway"]) != ri:
                    continue
                lj = float(schedule[j]["landing_time"])
                if li <= lj:
                    req = float(instance["separation"][i - 1][j - 1])
                    if lj - li < req - 1e-9:
                        return False, "sep"
                else:
                    req = float(instance["separation"][j - 1][i - 1])
                    if li - lj < req - 1e-9:
                        return False, "sep"
        return True, None

    def score(schedule):
        if penalty_of_schedule is not None:
            return float(penalty_of_schedule(schedule))
        s = 0.0
        for i in range(1, num_planes + 1):
            lt = float(schedule[i]["landing_time"])
            _, _, target, _, pe, pl = plane_data(i)
            if lt < target:
                s += (target - lt) * pe
            elif lt > target:
                s += (lt - target) * pl
        return s

    def construct_by_order(order):
        # Append-only greedy with runway choice minimizing induced penalty.
        runway_loads = [[] for _ in range(num_runways + 1)]  # list of (plane, landing_time)
        schedule = {}
        for pid in order:
            _, earliest, target, latest, pe, pl = plane_data(pid)
            best = None
            best_r = None
            best_t = None
            for r in range(1, num_runways + 1):
                lb = max(earliest, target)
                for qid, qtime in runway_loads[r]:
                    req = float(instance["separation"][qid - 1][pid - 1])
                    if qtime + req > lb:
                        lb = qtime + req
                if lb <= latest + 1e-12:
                    if lb < target:
                        pen = (target - lb) * pe
                    elif lb > target:
                        pen = (lb - target) * pl
                    else:
                        pen = 0.0
                    # small tie-breaker for tighter packing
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

    def make_orders():
        arr = []
        # target order
        arr.append(sorted(range(1, num_planes + 1), key=lambda i: (plane_data(i)[2], plane_data(i)[1], i)))
        # appearance order
        arr.append(sorted(range(1, num_planes + 1), key=lambda i: (plane_data(i)[0], plane_data(i)[2], i)))
        # tightness / urgency
        arr.append(sorted(range(1, num_planes + 1), key=lambda i: ((plane_data(i)[3] - plane_data(i)[1]), plane_data(i)[2], i)))
        # latest order
        arr.append(sorted(range(1, num_planes + 1), key=lambda i: (plane_data(i)[3], plane_data(i)[2], i)))
        # randomized variants
        base = list(range(1, num_planes + 1))
        for _ in range(3):
            tmp = base[:]
            rng.shuffle(tmp)
            arr.append(tmp)
        return arr

    best_schedule = None
    best_score = float("inf")

    # Try toolbox constructors if available
    candidates = []
    if greedy_target_time_construct is not None:
        try:
            candidates.append(greedy_target_time_construct())
        except Exception:
            pass
    if construct_by_appearance_order is not None:
        try:
            candidates.append(construct_by_appearance_order())
        except Exception:
            pass

    # Custom constructions
    for order in make_orders():
        if now() > deadline:
            break
        cand = construct_by_order(order)
        if cand is not None:
            candidates.append(cand)

    # Validate and keep the best
    feasible_candidates = []
    for sched in candidates:
        if now() > deadline:
            break
        if not isinstance(sched, dict):
            continue
        ok, _ = local_validate(sched)
        if ok:
            feasible_candidates.append(sched)

    # If we have no feasible candidate, try a simple repair via reassignments from toolbox on the best raw candidate
    if not feasible_candidates and candidates:
        for sched in candidates:
            if now() > deadline:
                break
            if not isinstance(sched, dict):
                continue
            # Try to repair by moving planes to better runways
            cur = dict(sched)
            for _ in range(min(3, num_planes)):
                if now() > deadline:
                    break
                improved = False
                for pid in range(1, num_planes + 1):
                    for r in range(1, num_runways + 1):
                        if int(cur[pid]["runway"]) == r:
                            continue
                        if apply_reassign_runway is None:
                            continue
                        try:
                            nxt = apply_reassign_runway(cur, pid, r)
                        except Exception:
                            continue
                        ok, _ = local_validate(nxt)
                        if ok:
                            cur = nxt
                            improved = True
                            break
                    if improved:
                        break
                if local_validate(cur)[0]:
                    feasible_candidates.append(cur)
                    break

    # Local search / improvement
    for sched in feasible_candidates:
        if now() > deadline:
            break
        cur = sched
        cur_score = score(cur)
        if cur_score < best_score:
            best_score = cur_score
            best_schedule = cur
        # Apply swap-based local search if available
        if apply_swap_landings is not None and now() < deadline:
            try:
                rem = max(0.1, deadline - now())
                nxt = apply_swap_landings(cur, t_limit=min(1.5, rem))
                ok, _ = local_validate(nxt)
                if ok:
                    nxt_score = score(nxt)
                    if nxt_score < best_score:
                        best_score = nxt_score
                        best_schedule = nxt
            except Exception:
                pass

    # As a fallback, try ILP if nothing feasible yet and time remains
    if best_schedule is None and ilp_aircraft_landing is not None and now() < deadline:
        try:
            rem = max(0.1, deadline - now())
            sched = ilp_aircraft_landing(time_limit_s=min(2.0, rem))
            if sched is not None:
                ok, _ = local_validate(sched)
                if ok:
                    best_schedule = sched
        except Exception:
            pass

    # Ultimate fallback: build a trivial but hopefully feasible schedule by sequential packing
    if best_schedule is None:
        order = sorted(range(1, num_planes + 1), key=lambda i: (plane_data(i)[2], plane_data(i)[3], i))
        sched = construct_by_order(order)
        if sched is None:
            # Try a very conservative runway-balanced packing
            runway_loads = [[] for _ in range(num_runways + 1)]
            sched = {}
            for pid in order:
                _, earliest, target, latest, pe, pl = plane_data(pid)
                placed = False
                for r in range(1, num_runways + 1):
                    lb = max(earliest, target)
                    for qid, qtime in runway_loads[r]:
                        req = float(instance["separation"][qid - 1][pid - 1])
                        if qtime + req > lb:
                            lb = qtime + req
                    if lb <= latest + 1e-12:
                        sched[pid] = {"landing_time": float(lb), "runway": r}
                        runway_loads[r].append((pid, float(lb)))
                        placed = True
                        break
                if not placed:
                    # If no runway works, place on the first runway at earliest/latest-clamped time
                    r = 1
                    lb = max(earliest, min(target, latest))
                    for qid, qtime in runway_loads[r]:
                        req = float(instance["separation"][qid - 1][pid - 1])
                        if qtime + req > lb:
                            lb = qtime + req
                    lb = min(max(lb, earliest), latest)
                    sched[pid] = {"landing_time": float(lb), "runway": r}
                    runway_loads[r].append((pid, float(lb)))
            best_schedule = sched
        else:
            best_schedule = sched

    # Final sanity pass: if invalid, rebuild from best known order and clamp as needed
    ok, _ = local_validate(best_schedule)
    if not ok:
        order = sorted(range(1, num_planes + 1), key=lambda i: (plane_data(i)[1], plane_data(i)[2], i))
        rebuilt = construct_by_order(order)
        if rebuilt is not None and local_validate(rebuilt)[0]:
            best_schedule = rebuilt
        else:
            # Last-resort minimal dict from current best_schedule-like structure
            if not isinstance(best_schedule, dict):
                best_schedule = {}
            for pid in range(1, num_planes + 1):
                if pid not in best_schedule or not isinstance(best_schedule[pid], dict):
                    _, earliest, target, latest, _, _ = plane_data(pid)
                    best_schedule[pid] = {"landing_time": float(min(max(target, earliest), latest)), "runway": 1}
            # This may still fail; but ensures a returned dict exists.

    return {"schedule": best_schedule}