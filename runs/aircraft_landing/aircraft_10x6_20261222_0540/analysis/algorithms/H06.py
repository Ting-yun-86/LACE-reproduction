def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import math
    import random

    start = time.time()
    time_limit_s = max(0.01, float(time_limit_s))
    deadline = start + time_limit_s * 0.985

    n = int(instance["num_planes"])
    r = int(instance["num_runways"])
    planes = instance["planes"]
    sep_mat = instance["separation"]

    rng = random.Random(0)

    def now():
        return time.time()

    def left():
        return deadline - time.time()

    def info(i):
        p = planes[i - 1]
        return (
            float(p.get("appearance", p["earliest"])),
            float(p["earliest"]),
            float(p["target"]),
            float(p["latest"]),
            float(p["penalty_early"]),
            float(p["penalty_late"]),
        )

    def sep(i, j):
        return float(sep_mat[i - 1][j - 1])

    def pen_time(i, t):
        _, e, tg, l, pe, pl = info(i)
        if t < tg:
            return (tg - t) * pe
        if t > tg:
            return (t - tg) * pl
        return 0.0

    def schedule_penalty(schedule):
        total = 0.0
        for i in range(1, n + 1):
            total += pen_time(i, schedule[i]["landing_time"])
        return total

    def validate(schedule):
        if not isinstance(schedule, dict) or len(schedule) != n:
            return False
        for i in range(1, n + 1):
            e = schedule.get(i)
            if not isinstance(e, dict):
                return False
            if "landing_time" not in e or "runway" not in e:
                return False
            rr = e["runway"]
            if not isinstance(rr, int) or rr < 1 or rr > r:
                return False
            t = float(e["landing_time"])
            _, earl, _, late, _, _ = info(i)
            if t < earl - 1e-9 or t > late + 1e-9:
                return False
        for i in range(1, n + 1):
            ti = float(schedule[i]["landing_time"])
            ri = int(schedule[i]["runway"])
            for j in range(i + 1, n + 1):
                if int(schedule[j]["runway"]) != ri:
                    continue
                tj = float(schedule[j]["landing_time"])
                if ti <= tj:
                    if tj - ti < sep(i, j) - 1e-9:
                        return False
                else:
                    if ti - tj < sep(j, i) - 1e-9:
                        return False
        return True

    def normalize(sol):
        if sol is None:
            return None
        if isinstance(sol, dict) and "schedule" in sol and isinstance(sol["schedule"], dict):
            return sol
        if isinstance(sol, dict) and len(sol) == n:
            return {"schedule": sol}
        return None

    def as_schedule(sol):
        if sol is None:
            return None
        return sol["schedule"] if isinstance(sol, dict) and "schedule" in sol else sol

    def build_runway_lists(schedule):
        loads = {k: [] for k in range(1, r + 1)}
        for pid, e in schedule.items():
            loads[int(e["runway"])].append((pid, float(e["landing_time"])))
        for k in loads:
            loads[k].sort(key=lambda x: (x[1], x[0]))
        return loads

    def insert_best(runloads, pid):
        _, e, tg, l, _, _ = info(pid)
        best = None
        for rr in range(1, r + 1):
            seq = runloads[rr]
            for idx in range(len(seq) + 1):
                lo = e
                hi = l
                if idx > 0:
                    p0, t0 = seq[idx - 1]
                    lo = max(lo, t0 + sep(p0, pid))
                if idx < len(seq):
                    p1, t1 = seq[idx]
                    hi = min(hi, t1 - sep(pid, p1))
                if lo <= hi + 1e-12:
                    t = min(max(tg, lo), hi)
                    key = (pen_time(pid, t), abs(t - tg), hi - lo, rr, idx)
                    if best is None or key < best[0]:
                        best = (key, rr, t, idx)
        return None if best is None else (best[1], best[2])

    def construct(order):
        loads = {k: [] for k in range(1, r + 1)}
        sched = {}
        for pid in order:
            choice = insert_best(loads, pid)
            if choice is None:
                return None
            rr, t = choice
            sched[pid] = {"landing_time": float(t), "runway": int(rr)}
            seq = loads[rr]
            k = 0
            while k < len(seq) and seq[k][1] <= t:
                k += 1
            seq.insert(k, (pid, t))
        return sched

    def repair_by_repack(schedule):
        # Re-pack each runway in current order, snapping each plane as close to target as feasible.
        loads = build_runway_lists(schedule)
        out = {}
        for rr in range(1, r + 1):
            seq = loads[rr]
            prev_t = None
            prev_pid = None
            for idx, (pid, _) in enumerate(seq):
                _, e, tg, l, _, _ = info(pid)
                lo = e
                hi = l
                if prev_pid is not None:
                    lo = max(lo, prev_t + sep(prev_pid, pid))
                # future constraints are not known here; only forward pack greedily
                t = min(max(tg, lo), hi)
                if t > hi + 1e-12:
                    return None
                out[pid] = {"landing_time": float(t), "runway": int(rr)}
                prev_pid, prev_t = pid, t
        if len(out) != n or not validate(out):
            return None
        return out

    def runway_sequences(schedule):
        seqs = {k: [] for k in range(1, r + 1)}
        for pid in range(1, n + 1):
            e = schedule[pid]
            seqs[int(e["runway"])].append((pid, float(e["landing_time"])))
        for rr in seqs:
            seqs[rr].sort(key=lambda x: (x[1], x[0]))
        return seqs

    def move_plane(schedule, pid, new_r):
        cur = schedule[pid]["runway"]
        if cur == new_r:
            return schedule
        seqs = runway_sequences(schedule)
        seqs[cur] = [(p, t) for (p, t) in seqs[cur] if p != pid]
        # Insert pid in best possible position on new_r
        _, e, tg, l, _, _ = info(pid)
        best = None
        seq = seqs[new_r]
        for idx in range(len(seq) + 1):
            lo = e
            hi = l
            if idx > 0:
                p0, t0 = seq[idx - 1]
                lo = max(lo, t0 + sep(p0, pid))
            if idx < len(seq):
                p1, t1 = seq[idx]
                hi = min(hi, t1 - sep(pid, p1))
            if lo <= hi + 1e-12:
                t = min(max(tg, lo), hi)
                key = (pen_time(pid, t), abs(t - tg), idx)
                if best is None or key < best[0]:
                    best = (key, t, idx)
        if best is None:
            return None
        new_sched = {k: {"landing_time": float(v["landing_time"]), "runway": int(v["runway"])} for k, v in schedule.items()}
        # rebuild new runway and repack locally by simple sequential feasible times
        seqs[new_r].insert(best[2], (pid, best[1]))
        # repack only affected runways
        for rr in (cur, new_r):
            seq = seqs[rr]
            prev_pid = None
            prev_t = None
            for idx, (p, _) in enumerate(seq):
                _, e2, tg2, l2, _, _ = info(p)
                lo = e2
                if prev_pid is not None:
                    lo = max(lo, prev_t + sep(prev_pid, p))
                t2 = min(max(tg2, lo), l2)
                if t2 > l2 + 1e-12:
                    return None
                new_sched[p] = {"landing_time": float(t2), "runway": int(rr)}
                prev_pid, prev_t = p, t2
        return new_sched if validate(new_sched) else None

    def swap_planes(schedule, i, j):
        if i == j:
            return None
        ri = int(schedule[i]["runway"])
        rj = int(schedule[j]["runway"])
        if ri == rj:
            return None
        seqs = runway_sequences(schedule)
        seqs[ri] = [(p, t) for (p, t) in seqs[ri] if p != i]
        seqs[rj] = [(p, t) for (p, t) in seqs[rj] if p != j]
        # try placing i on rj and j on ri using insertion feasibility
        def best_insert(pid, rr, seq):
            _, e, tg, l, _, _ = info(pid)
            best = None
            for idx in range(len(seq) + 1):
                lo = e
                hi = l
                if idx > 0:
                    p0, t0 = seq[idx - 1]
                    lo = max(lo, t0 + sep(p0, pid))
                if idx < len(seq):
                    p1, t1 = seq[idx]
                    hi = min(hi, t1 - sep(pid, p1))
                if lo <= hi + 1e-12:
                    t = min(max(tg, lo), hi)
                    key = (pen_time(pid, t), abs(t - tg), idx)
                    if best is None or key < best[0]:
                        best = (key, t, idx)
            return best
        bi = best_insert(i, rj, seqs[rj])
        if bi is None:
            return None
        seqs[rj].insert(bi[2], (i, bi[1]))
        bj = best_insert(j, ri, seqs[ri])
        if bj is None:
            return None
        seqs[ri].insert(bj[2], (j, bj[1]))
        out = {}
        for rr in range(1, r + 1):
            prev_pid = None
            prev_t = None
            for p, _ in seqs[rr]:
                _, e, tg, l, _, _ = info(p)
                lo = e
                if prev_pid is not None:
                    lo = max(lo, prev_t + sep(prev_pid, p))
                t = min(max(tg, lo), l)
                if t > l + 1e-12:
                    return None
                out[p] = {"landing_time": float(t), "runway": int(rr)}
                prev_pid, prev_t = p, t
        return out if validate(out) else None

    def criticality(i):
        _, e, tg, l, pe, pl = info(i)
        width = max(1e-9, l - e)
        slack = min(tg - e, l - tg)
        return (pe + pl) / width + 0.5 / max(1e-9, slack + 1e-9)

    def candidate_orders():
        ids = list(range(1, n + 1))
        inf = {i: info(i) for i in ids}
        orders = [
            sorted(ids, key=lambda i: (inf[i][2], inf[i][1], i)),
            sorted(ids, key=lambda i: (inf[i][1], inf[i][2], i)),
            sorted(ids, key=lambda i: (inf[i][3], inf[i][2], i)),
            sorted(ids, key=lambda i: (inf[i][3] - inf[i][1], inf[i][2], i)),
            sorted(ids, key=lambda i: (-criticality(i), inf[i][2], i)),
            sorted(ids, key=lambda i: (inf[i][0], inf[i][2], i)),
        ]
        # Randomized perturbations for diversification
        base = ids[:]
        for _ in range(4):
            tmp = base[:]
            rng.shuffle(tmp)
            tmp.sort(key=lambda i: (inf[i][2] + 0.03 * rng.random(), inf[i][1]))
            orders.append(tmp)
        return orders

    def local_search(schedule):
        if schedule is None:
            return None
        best = schedule
        best_val = schedule_penalty(best)
        improved = True
        rounds = 0
        while improved and left() > 0.02 and rounds < 6:
            improved = False
            rounds += 1
            # Focus on most expensive planes
            ranked = sorted(range(1, n + 1), key=lambda i: pen_time(i, best[i]["landing_time"]), reverse=True)
            # Try relocations
            for pid in ranked[: min(n, 12)]:
                if left() <= 0.02:
                    break
                cur_r = int(best[pid]["runway"])
                for rr in range(1, r + 1):
                    if rr == cur_r:
                        continue
                    cand = move_plane(best, pid, rr)
                    if cand is not None:
                        v = schedule_penalty(cand)
                        if v + 1e-12 < best_val:
                            best, best_val = cand, v
                            improved = True
                            break
                if improved:
                    break
            if improved:
                continue
            # Try pairwise swaps across runways
            limit_i = min(n, 18)
            pool = ranked[:limit_i]
            for a in range(len(pool)):
                if left() <= 0.02:
                    break
                i = pool[a]
                for b in range(a + 1, len(pool)):
                    j = pool[b]
                    if best[i]["runway"] == best[j]["runway"]:
                        continue
                    cand = swap_planes(best, i, j)
                    if cand is not None:
                        v = schedule_penalty(cand)
                        if v + 1e-12 < best_val:
                            best, best_val = cand, v
                            improved = True
                            break
                if improved:
                    break
            if improved:
                continue
            # Small runway re-pack based on current runway assignments
            cand = repair_by_repack(best)
            if cand is not None:
                v = schedule_penalty(cand)
                if v + 1e-12 < best_val:
                    best, best_val = cand, v
                    improved = True
        return best

    best = None
    best_val = math.inf

    # Initial solutions
    for order in candidate_orders():
        if left() <= 0.05:
            break
        cand = construct(order)
        if cand is not None and validate(cand):
            v = schedule_penalty(cand)
            if v < best_val:
                best, best_val = cand, v

    # Tool constructors as fallbacks / diversification
    if left() > 0.05:
        for name in ("greedy_target_time_construct", "construct_by_appearance_order"):
            if name in tools:
                try:
                    cand = normalize(tools[name]())
                    if cand is not None and validate(cand["schedule"]):
                        v = schedule_penalty(cand["schedule"])
                        if v < best_val:
                            best, best_val = cand["schedule"], v
                except Exception:
                    pass

    if best is None and left() > 0.1 and "ilp_aircraft_landing" in tools:
        try:
            cand = normalize(tools["ilp_aircraft_landing"](time_limit_s=max(0.05, min(2.0, left() * 0.8))))
            if cand is not None and validate(cand["schedule"]):
                best, best_val = cand["schedule"], schedule_penalty(cand["schedule"])
        except Exception:
            pass

    # If no feasible solution yet, use a conservative construction based on target order and then try repair
    if best is None:
        ids = list(range(1, n + 1))
        ids.sort(key=lambda i: (info(i)[2], info(i)[1], i))
        cand = construct(ids)
        if cand is not None and validate(cand):
            best, best_val = cand, schedule_penalty(cand)

    # Local improvement
    if best is not None and left() > 0.03:
        try:
            cand = local_search(best)
            if cand is not None and validate(cand):
                v = schedule_penalty(cand)
                if v <= best_val + 1e-12:
                    best, best_val = cand, v
        except Exception:
            pass

    # Final safety: search a few more constructions if needed
    if best is None or not validate(best):
        for order in candidate_orders():
            if left() <= 0.03:
                break
            cand = construct(order)
            if cand is not None and validate(cand):
                best = cand
                break

    if best is None:
        # Absolute last resort: return a syntactically valid schedule at earliest times.
        best = {}
        for i in range(1, n + 1):
            _, e, _, _, _, _ = info(i)
            best[i] = {"landing_time": float(e), "runway": 1}

    out = {"schedule": {}}
    for i in range(1, n + 1):
        e = best[i]
        out["schedule"][i] = {"landing_time": float(e["landing_time"]), "runway": int(e["runway"])}
    return out