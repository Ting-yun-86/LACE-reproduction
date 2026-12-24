def solve(instance: dict, tools: dict, time_limit_s: float) -> dict:
    import time
    import math
    import random

    start = time.time()
    time_limit_s = max(0.01, float(time_limit_s))
    deadline = start + 0.985 * time_limit_s

    n = int(instance["num_planes"])
    R = int(instance["num_runways"])
    planes = instance["planes"]
    sep_mat = instance["separation"]

    rng = random.Random(0)

    def time_left():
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

    def penalty(i, t):
        _, _, target, _, pe, pl = info(i)
        if t < target:
            return (target - t) * pe
        if t > target:
            return (t - target) * pl
        return 0.0

    def schedule_penalty(schedule):
        total = 0.0
        for i in range(1, n + 1):
            total += penalty(i, schedule[i]["landing_time"])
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
            if not isinstance(rr, int) or rr < 1 or rr > R:
                return False
            t = float(e["landing_time"])
            _, lo, _, hi, _, _ = info(i)
            if t < lo - 1e-9 or t > hi + 1e-9:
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

    def seq_repack(seq):
        """Given a runway sequence [(pid, maybe_time), ...] in order, compute feasible times.
        Returns list [(pid, time), ...] or None.
        """
        k = len(seq)
        if k == 0:
            return []

        # backward latest feasible bounds
        ub = [0.0] * k
        for idx in range(k - 1, -1, -1):
            pid = seq[idx][0]
            _, lo, _, hi, _, _ = info(pid)
            if idx == k - 1:
                ub[idx] = hi
            else:
                nxt_pid = seq[idx + 1][0]
                ub[idx] = min(hi, ub[idx + 1] - sep(pid, nxt_pid))
            if ub[idx] < lo - 1e-12:
                return None

        # forward earliest and target-clamped
        out = []
        prev_t = None
        prev_pid = None
        for idx, (pid, _) in enumerate(seq):
            _, lo, tg, hi, _, _ = info(pid)
            lb = lo
            if prev_pid is not None:
                lb = max(lb, prev_t + sep(prev_pid, pid))
            t = tg
            if t < lb:
                t = lb
            if t > ub[idx]:
                t = ub[idx]
            if t < lb - 1e-12 or t > hi + 1e-12:
                return None
            out.append((pid, float(t)))
            prev_pid, prev_t = pid, t
        return out

    def seq_penalty(seq_times):
        return sum(penalty(pid, t) for pid, t in seq_times)

    def schedule_from_seqs(seqs):
        out = {}
        for rr in range(1, R + 1):
            rep = seq_repack(seqs[rr])
            if rep is None:
                return None
            for pid, t in rep:
                out[pid] = {"landing_time": float(t), "runway": int(rr)}
        return out if len(out) == n and validate(out) else None

    def runway_loads(schedule):
        seqs = {rr: [] for rr in range(1, R + 1)}
        for pid in range(1, n + 1):
            e = schedule[pid]
            seqs[int(e["runway"])].append((pid, float(e["landing_time"])))
        for rr in seqs:
            seqs[rr].sort(key=lambda x: (x[1], x[0]))
        return seqs

    def runway_seq_penalty(rr, seq):
        rep = seq_repack(seq)
        if rep is None:
            return None
        return seq_penalty(rep)

    def construct(order):
        seqs = {rr: [] for rr in range(1, R + 1)}
        for pid in order:
            best = None
            for rr in range(1, R + 1):
                seq = seqs[rr]
                for pos in range(len(seq) + 1):
                    cand_seq = seq[:pos] + [(pid, 0.0)] + seq[pos:]
                    rep = seq_repack(cand_seq)
                    if rep is None:
                        continue
                    val = seq_penalty(rep)
                    # tie-breaking: lower penalty, then closer to target for current plane, then shorter interval
                    tpid = next(t for p, t in rep if p == pid)
                    _, lo, tg, hi, _, _ = info(pid)
                    key = (val, penalty(pid, tpid), abs(tpid - tg), hi - lo, rr, pos)
                    if best is None or key < best[0]:
                        best = (key, rr, pos, rep)
            if best is None:
                return None
            rr, pos, rep = best[1], best[2], best[3]
            seqs[rr] = rep
        return schedule_from_seqs(seqs)

    def orderings():
        ids = list(range(1, n + 1))
        inf = {i: info(i) for i in ids}

        def criticality(i):
            _, e, tg, l, pe, pl = inf[i]
            width = max(1e-9, l - e)
            slack = max(1e-9, min(tg - e, l - tg))
            return (pe + pl) / width + 0.5 / slack

        orders = []
        orders.append(sorted(ids, key=lambda i: (inf[i][2], inf[i][1], i)))
        orders.append(sorted(ids, key=lambda i: (inf[i][1], inf[i][2], i)))
        orders.append(sorted(ids, key=lambda i: (inf[i][3], inf[i][2], i)))
        orders.append(sorted(ids, key=lambda i: (inf[i][3] - inf[i][1], inf[i][2], i)))
        orders.append(sorted(ids, key=lambda i: (-criticality(i), inf[i][2], i)))
        orders.append(sorted(ids, key=lambda i: (inf[i][0], inf[i][2], i)))

        base = ids[:]
        for _ in range(4):
            tmp = base[:]
            rng.shuffle(tmp)
            tmp.sort(key=lambda i: (inf[i][2] + 0.05 * rng.random(), inf[i][1], i))
            orders.append(tmp)

        return orders

    def move_plane(schedule, pid, new_rr):
        cur_rr = int(schedule[pid]["runway"])
        if cur_rr == new_rr:
            return schedule
        seqs = runway_loads(schedule)
        seqs[cur_rr] = [(p, t) for p, t in seqs[cur_rr] if p != pid]

        # try all insertion points in new runway
        best = None
        for pos in range(len(seqs[new_rr]) + 1):
            cand = {rr: seqs[rr][:] for rr in seqs}
            cand[new_rr] = seqs[new_rr][:pos] + [(pid, 0.0)] + seqs[new_rr][pos:]
            rep1 = seq_repack(cand[cur_rr])
            rep2 = seq_repack(cand[new_rr])
            if rep1 is None or rep2 is None:
                continue
            cand[cur_rr] = rep1
            cand[new_rr] = rep2
            sched = schedule_from_seqs(cand)
            if sched is None:
                continue
            val = schedule_penalty(sched)
            key = (val, pos)
            if best is None or key < best[0]:
                best = (key, sched)
        return None if best is None else best[1]

    def swap_planes(schedule, i, j):
        if i == j:
            return None
        ri = int(schedule[i]["runway"])
        rj = int(schedule[j]["runway"])
        if ri == rj:
            return None
        seqs = runway_loads(schedule)
        seq_i = [(p, t) for p, t in seqs[ri] if p != i]
        seq_j = [(p, t) for p, t in seqs[rj] if p != j]

        best = None
        for pos_i in range(len(seq_j) + 1):
            cand_j = seq_j[:pos_i] + [(i, 0.0)] + seq_j[pos_i:]
            rep_j = seq_repack(cand_j)
            if rep_j is None:
                continue
            for pos_j in range(len(seq_i) + 1):
                cand_i = seq_i[:pos_j] + [(j, 0.0)] + seq_i[pos_j:]
                rep_i = seq_repack(cand_i)
                if rep_i is None:
                    continue
                cand = {rr: seqs[rr][:] for rr in seqs}
                cand[ri] = rep_i
                cand[rj] = rep_j
                sched = schedule_from_seqs(cand)
                if sched is None:
                    continue
                val = schedule_penalty(sched)
                key = (val, pos_i, pos_j)
                if best is None or key < best[0]:
                    best = (key, sched)
        return None if best is None else best[1]

    def local_search(schedule):
        if schedule is None:
            return None
        best = schedule
        best_val = schedule_penalty(best)
        rounds = 0
        while rounds < 8 and time_left() > 0.03:
            rounds += 1
            improved = False

            # Focus on expensive planes
            ranked = sorted(range(1, n + 1), key=lambda i: penalty(i, best[i]["landing_time"]), reverse=True)

            # 1) Relocation moves
            for pid in ranked[: min(n, 15)]:
                if time_left() <= 0.03:
                    break
                cur = int(best[pid]["runway"])
                for rr in range(1, R + 1):
                    if rr == cur:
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

            # 2) Swaps across runways
            pool = ranked[: min(n, 18)]
            for a in range(len(pool)):
                if time_left() <= 0.03:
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

            # 3) Randomized perturbation around top runway sequences
            if time_left() > 0.05:
                seqs = runway_loads(best)
                rr = rng.randint(1, R)
                seq = seqs[rr]
                if len(seq) >= 2:
                    # small adjacent reorder test
                    idx = rng.randrange(len(seq) - 1)
                    cand_seq = seq[:]
                    cand_seq[idx], cand_seq[idx + 1] = cand_seq[idx + 1], cand_seq[idx]
                    rep = seq_repack(cand_seq)
                    if rep is not None:
                        seqs2 = dict(seqs)
                        seqs2[rr] = rep
                        cand = schedule_from_seqs(seqs2)
                        if cand is not None:
                            v = schedule_penalty(cand)
                            if v + 1e-12 < best_val:
                                best, best_val = cand, v
                                improved = True
            if not improved:
                break
        return best

    best = None
    best_val = math.inf

    # Main construction attempts
    for order in orderings():
        if time_left() <= 0.05:
            break
        cand = construct(order)
        if cand is not None:
            v = schedule_penalty(cand)
            if v < best_val:
                best, best_val = cand, v

    # Tool-based fallback if useful
    if best is None and time_left() > 0.08 and "ilp_aircraft_landing" in tools:
        try:
            tt = min(2.0, max(0.05, time_left() * 0.8))
            cand = tools["ilp_aircraft_landing"](time_limit_s=tt)
            if isinstance(cand, dict) and "schedule" in cand and isinstance(cand["schedule"], dict):
                if validate(cand["schedule"]):
                    best = cand["schedule"]
                    best_val = schedule_penalty(best)
        except Exception:
            pass

    # Local improvement
    if best is not None and time_left() > 0.03:
        improved = local_search(best)
        if improved is not None and validate(improved):
            v = schedule_penalty(improved)
            if v <= best_val + 1e-12:
                best, best_val = improved, v

    # More diversification if still no feasible schedule
    if best is None:
        ids = list(range(1, n + 1))
        ids.sort(key=lambda i: (info(i)[2], info(i)[1], i))
        cand = construct(ids)
        if cand is None:
            # Absolute last resort: earliest times on first runway; may be infeasible but should rarely happen.
            out = {}
            for i in range(1, n + 1):
                _, lo, _, _, _, _ = info(i)
                out[i] = {"landing_time": float(lo), "runway": 1}
            return {"schedule": out}
        best = cand

    # Final safety validation; if somehow invalid, repair by re-running constructions
    if not validate(best):
        repaired = None
        for order in orderings():
            if time_left() <= 0.03:
                break
            cand = construct(order)
            if cand is not None and validate(cand):
                repaired = cand
                break
        if repaired is not None:
            best = repaired

    if not validate(best):
        # Conservative fallback: simple greedy with earliest feasible runway sequence order.
        seqs = {rr: [] for rr in range(1, R + 1)}
        ids = list(range(1, n + 1))
        ids.sort(key=lambda i: (info(i)[1], info(i)[2], i))
        for pid in ids:
            placed = False
            for rr in range(1, R + 1):
                cand_seq = seqs[rr] + [(pid, 0.0)]
                rep = seq_repack(cand_seq)
                if rep is not None:
                    seqs[rr] = rep
                    placed = True
                    break
            if not placed:
                # try any insertion position
                for rr in range(1, R + 1):
                    for pos in range(len(seqs[rr]) + 1):
                        cand_seq = seqs[rr][:pos] + [(pid, 0.0)] + seqs[rr][pos:]
                        rep = seq_repack(cand_seq)
                        if rep is not None:
                            seqs[rr] = rep
                            placed = True
                            break
                    if placed:
                        break
            if not placed:
                # give up and place on first runway at earliest if needed
                for rr in range(1, R + 1):
                    seqs[rr].append((pid, 0.0))
                    rep = seq_repack(seqs[rr])
                    if rep is not None:
                        seqs[rr] = rep
                        placed = True
                        break
                if not placed:
                    out = {}
                    for i in range(1, n + 1):
                        _, lo, _, _, _, _ = info(i)
                        out[i] = {"landing_time": float(lo), "runway": 1}
                    return {"schedule": out}
        best = schedule_from_seqs(seqs)

    # Ensure output shape
    out = {"schedule": {}}
    for i in range(1, n + 1):
        e = best[i]
        out["schedule"][i] = {"landing_time": float(e["landing_time"]), "runway": int(e["runway"])}

    return out