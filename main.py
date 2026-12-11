#!/usr/bin/env python3
"""Single-source shortest path solver for large sparse directed graphs.

Bounty: "Shortest Path Blitz: Fastest Solver Wins" (make.fun)
Prize: $2 total (1st $1.30 / 2nd $0.40 / 3rd $0.30). Ends Sat, Dec 12, 2026, 11:00 PM UTC.

Spec implemented (from the public bounty page):
  * Python 3.13, standard library only, no network access.
  * Input (stdin), one case: one line "N M Q", then M lines "u v w" for a
    directed edge u -> v of weight w (non-negative integer), then Q lines
    "s t" per query.
  * Output (stdout): one line per query, the exact minimum total weight
    from s to t, or -1 when t is unreachable.

Method:
  * Fast bulk int parsing; adjacency stored as CSR (flat `to` / `weight`
    arrays with `head` offsets) for a tight Dijkstra inner loop.
  * Queries grouped by source. A source with >= 2 distinct targets gets
    one forward Dijkstra with early stop (halts once every target for
    that source is settled). A source with a single target gets a
    bidirectional Dijkstra on the forward + reverse CSR graphs.
  * Distance/visited arrays use a run-stamp so no O(N) clearing is ever
    needed between searches. s == t answers 0 immediately.

Indexing note (assumption, see README): node ids are taken as 0-based
when the largest id is N-1, and as 1-based when the largest id is N
(node 0 is then unused). The brief does not state the convention.

I/O (per the competition rules, which override the brief): the harness
places the case in /input/<id>.in and reads the answers from
/output/<id>.out; stdin is closed and stdout is not read there. Locally
the solver falls back to stdin/stdout when /input holds no .in file.
"""

import glob
import os
import sys
import heapq

INF = float("inf")


def _read_input():
    """Read the test case: /input/<id>.in in the harness, else stdin.

    Returns (raw_bytes, out_path or None). The harness places the case
    in /input/<id>.in (the only file in /input) and reads the answers
    from /output/<id>.out; stdin is closed and stdout is not read there.
    Locally (no /input/*.in) stdin is used instead.
    """
    ins = sorted(glob.glob("/input/*.in"))
    if ins:
        with open(ins[0], "rb") as f:
            raw = f.read()
        stem = os.path.basename(ins[0])
        if stem.endswith(".in"):
            stem = stem[:-3]
        return raw, "/output/" + stem + ".out"
    return sys.stdin.buffer.read(), None


def _write_out(text, out_path):
    """Write answers to /output/<id>.out in the harness, else stdout."""
    if out_path is not None:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text + "\n" if text else "")
    else:
        sys.stdout.write(text)


def solve() -> None:
    raw, out_path = _read_input()
    data = list(map(int, raw.split()))
    if not data:
        _write_out("", out_path)
        return
    N, M, Q = data[0], data[1], data[2]
    p = 3

    # ---- node-id convention: 0-based unless the max id equals N --------
    # edges occupy data[3 : 3+3M], queries data[3+3M : 3+3M+2Q]
    e_end = 3 + 3 * M
    q_end = e_end + 2 * Q
    # max() over strided slices is C-speed; guard empty sections
    max_id = -1
    if M:
        mu = max(data[3:e_end:3])
        mv = max(data[4:e_end:3])
        max_id = mu if mu >= mv else mv
    if Q:
        ms = max(data[e_end:q_end:2])
        mt = max(data[e_end + 1:q_end:2])
        if ms > max_id:
            max_id = ms
        if mt > max_id:
            max_id = mt
    size = N if max_id < N else max_id + 1
    if size <= 0:
        return

    # ---- build forward CSR ---------------------------------------------
    head = [0] * (size + 1)
    eu = [0] * M
    ev = [0] * M
    ew = [0] * M
    for i in range(M):
        u = data[p]
        v = data[p + 1]
        w = data[p + 2]
        p += 3
        if u == v:
            # self-loop can never improve a non-negative-weight path
            eu[i] = -1
            continue
        eu[i] = u
        ev[i] = v
        ew[i] = w
        head[u + 1] += 1
    # dedupe parallel edges: keep the smallest weight per (u, v) pair.
    # Fewer edges means a smaller CSR and less work in every Dijkstra run.
    if M:
        best_w = {}
        for i in range(M):
            u = eu[i]
            if u < 0:
                continue
            key = (u, ev[i])
            w = ew[i]
            prev = best_w.get(key)
            if prev is None or w < prev:
                best_w[key] = w
        eu = [u for (u, _v) in best_w]
        ev = [v for (_u, v) in best_w]
        ew = list(best_w.values())
        M = len(eu)
        head = [0] * (size + 1)
        for u in eu:
            head[u + 1] += 1
    # prefix sums -> head[i] is the start offset of node i
    s = 0
    for i in range(size):
        s += head[i + 1]
        head[i + 1] = s
    to_arr = [0] * M
    w_arr = [0] * M
    # cur holds the next free slot per node; head is the final offsets
    cur = head[:]
    for i in range(M):
        u = eu[i]
        if u < 0:
            continue
        j = cur[u]
        to_arr[j] = ev[i]
        w_arr[j] = ew[i]
        cur[u] = j + 1

    # ---- read queries, group by source ---------------------------------
    ans = [-1] * Q
    # queries stored as (source, target, index); s == t answered at once
    by_src = {}
    for qi in range(Q):
        s_node = data[p]
        t_node = data[p + 1]
        p += 2
        if s_node == t_node:
            ans[qi] = 0
            continue
        lst = by_src.get(s_node)
        if lst is None:
            by_src[s_node] = [(t_node, qi)]
        else:
            lst.append((t_node, qi))

    if not by_src:
        _write_out("\n".join(map(str, ans)), out_path)
        return

    # ---- shared Dijkstra state (run-stamped, no clearing) --------------
    dist = [0] * size
    vis = [0] * size
    dist_b = [0] * size
    vis_b = [0] * size
    run = 0
    heappush = heapq.heappush
    heappop = heapq.heappop

    # reverse CSR is built lazily, only if a singleton source needs it
    r_head = None
    r_to = None
    r_w = None

    def build_reverse():
        nonlocal r_head, r_to, r_w
        rh = [0] * (size + 1)
        for i in range(M):
            u = eu[i]
            if u < 0:
                continue
            rh[ev[i] + 1] += 1
        t = 0
        for i in range(size):
            t += rh[i + 1]
            rh[i + 1] = t
        rt = [0] * M
        rw = [0] * M
        cur2 = rh[:]
        for i in range(M):
            u = eu[i]
            if u < 0:
                continue
            j = cur2[ev[i]]
            rt[j] = u
            rw[j] = ew[i]
            cur2[ev[i]] = j + 1
        r_head, r_to, r_w = rh, rt, rw

    def dijkstra_forward(src, targets):
        """targets: dict target -> list of query indices. Fills ans."""
        nonlocal run
        run += 1
        my = run
        head_l = head
        to_l = to_arr
        w_l = w_arr
        dist_l = dist
        vis_l = vis
        dist_l[src] = 0
        vis_l[src] = my
        heap = [(0, src)]
        remaining = len(targets)
        while heap:
            d, u = heappop(heap)
            if vis_l[u] != my or d != dist_l[u]:
                continue
            lst = targets.get(u)
            if lst is not None:
                for qi in lst:
                    ans[qi] = d
                remaining -= 1
                if remaining == 0:
                    return
            du1 = d
            for ei in range(head_l[u], head_l[u + 1]):
                v = to_l[ei]
                nd = du1 + w_l[ei]
                if vis_l[v] != my or nd < dist_l[v]:
                    dist_l[v] = nd
                    vis_l[v] = my
                    heappush(heap, (nd, v))

    def dijkstra_bidir(src, tgt):
        """Bidirectional Dijkstra for a single (src, tgt) pair."""
        nonlocal run
        run += 1
        my = run
        dist_f = dist
        vis_f = vis
        head_l = head
        to_l = to_arr
        w_l = w_arr
        rh_l = r_head
        rt_l = r_to
        rw_l = r_w
        dist_f[src] = 0
        vis_f[src] = my
        dist_b[tgt] = 0
        vis_b[tgt] = my
        hf = [(0, src)]
        hb = [(0, tgt)]
        best = INF
        while hf and hb:
            if hf[0][0] + hb[0][0] >= best:
                break
            if hf[0][0] <= hb[0][0]:
                d, u = heappop(hf)
                if vis_f[u] != my or d != dist_f[u]:
                    continue
                if vis_b[u] == my:
                    tot = d + dist_b[u]
                    if tot < best:
                        best = tot
                for ei in range(head_l[u], head_l[u + 1]):
                    v = to_l[ei]
                    nd = d + w_l[ei]
                    if vis_f[v] != my or nd < dist_f[v]:
                        dist_f[v] = nd
                        vis_f[v] = my
                        heappush(hf, (nd, v))
                        if vis_b[v] == my:
                            tot = nd + dist_b[v]
                            if tot < best:
                                best = tot
            else:
                d, u = heappop(hb)
                if vis_b[u] != my or d != dist_b[u]:
                    continue
                if vis_f[u] == my:
                    tot = dist_f[u] + d
                    if tot < best:
                        best = tot
                for ei in range(rh_l[u], rh_l[u + 1]):
                    v = rt_l[ei]
                    nd = d + rw_l[ei]
                    if vis_b[v] != my or nd < dist_b[v]:
                        dist_b[v] = nd
                        vis_b[v] = my
                        heappush(hb, (nd, v))
                        if vis_f[v] == my:
                            tot = dist_f[v] + nd
                            if tot < best:
                                best = tot
        return -1 if best == INF else best

    for src, qlist in by_src.items():
        # distinct targets for this source
        targets = {}
        for t_node, qi in qlist:
            lst = targets.get(t_node)
            if lst is None:
                targets[t_node] = [qi]
            else:
                lst.append(qi)
        if len(targets) == 1:
            t_node, qidxs = next(iter(targets.items()))
            if r_head is None:
                build_reverse()
            d = dijkstra_bidir(src, t_node)
            for qi in qidxs:
                ans[qi] = d
        else:
            dijkstra_forward(src, targets)

    _write_out("\n".join(map(str, ans)), out_path)


if __name__ == "__main__":
    solve()
