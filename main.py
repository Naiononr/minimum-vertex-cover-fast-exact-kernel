#!/usr/bin/env python3
"""Minimum vertex cover, exact and fast, for batches of graphs (N <= 40).

Answer per graph = N - (size of a maximum independent set).
Solver: bitmask branch-and-bound.
  * sparse / small graphs: leaf+isolated kernelisation, split into
    connected components, branch on a highest-degree vertex
    (in the independent set, or out of it);
  * denser graphs: maximum-clique branch-and-bound (BBMC style) on the
    complement graph, bounded by a greedy clique cover of the remaining
    vertices (colouring of the complement), with a greedy independent
    set as the initial incumbent.  Medium-density components are first
    kernelised, split, and relabelled by degree.
Reads /input/<id>.in (or $MAKEFUN_INPUT_DIR), writes /output/<id>.out
(or $MAKEFUN_OUTPUT_DIR).  Falls back to stdin/stdout when no input
directory exists, for local checks.
"""
import os
import sys

sys.setrecursionlimit(10000)
BIT = [1 << i for i in range(64)]


def mis_branch(adj, mask):
    """MIS size inside mask: degree<=1 reductions + max-degree branching."""
    def rec(mask):
        cnt = 0
        while True:
            if not mask:
                return cnt
            m = mask
            best = -1
            bestd = -1
            low = -1
            lowd = 0
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                d = (adj[v] & mask).bit_count()
                if d <= 1:
                    low = v
                    lowd = d
                    break
                if d > bestd:
                    bestd = d
                    best = v
            if low >= 0:
                cnt += 1
                mask &= ~(BIT[low] | (adj[low] & mask if lowd else 0))
                continue
            v = best
            a = rec(mask & ~(BIT[v] | adj[v])) + 1
            b = rec(mask & ~BIT[v])
            return cnt + (a if a > b else b)
    return rec(mask)


def mis_bbmc(adj, n, relabel):
    """MIS size via max-clique BBMC on the complement graph."""
    if relabel:
        order = sorted(range(n), key=lambda v: adj[v].bit_count())
        inv = [0] * n
        for new, old in enumerate(order):
            inv[old] = new
        ladj = [0] * n
        for new, old in enumerate(order):
            mm = adj[old]
            lm = 0
            while mm:
                b = mm & -mm
                mm ^= b
                lm |= BIT[inv[b.bit_length() - 1]]
            ladj[new] = lm
        adj = ladj
    full = (1 << n) - 1
    cadj = [full ^ adj[v] ^ BIT[v] for v in range(n)]
    # Greedy incumbent: min-degree greedy when relabelled (sparse-ish),
    # cheap index scan otherwise (dense: incumbent rarely binds).
    best = 0
    m = full
    if relabel:
        while m:
            mm = m
            bv = -1
            bd = 99
            while mm:
                b = mm & -mm
                v = b.bit_length() - 1
                mm ^= b
                d = (adj[v] & m).bit_count()
                if d < bd:
                    bd = d
                    bv = v
            best += 1
            m &= ~(BIT[bv] | adj[bv])
    else:
        for v in range(n):
            if (m >> v) & 1:
                best += 1
                m &= ~(BIT[v] | adj[v])

    adj_l = adj
    cadj_l = cadj
    bit = BIT

    def expand(depth, P):
        nonlocal best
        # Greedy clique cover of P in adj = colouring of complement:
        # colours[i] bounds any independent set inside verts[:i+1].
        verts = []
        colors = []
        vappend = verts.append
        cappend = colors.append
        color = 0
        PP = P
        while PP:
            color += 1
            Q = PP
            while Q:
                b = Q & -Q
                v = b.bit_length() - 1
                vappend(v)
                cappend(color)
                PP &= ~b
                Q &= adj_l[v]
                Q &= PP
        for i in range(len(verts) - 1, -1, -1):
            if depth + colors[i] <= best:
                return
            v = verts[i]
            newP = P & cadj_l[v]
            if newP:
                expand(depth + 1, newP)
            elif depth + 1 > best:
                best = depth + 1
            P &= ~bit[v]

    expand(0, full)
    return best


def mis_kernel(adj, n, use_bbmc):
    """Kernelise degree<=1 vertices, split components, solve each."""
    mask = (1 << n) - 1
    taken = 0
    while True:
        m = mask
        found = -1
        fd = 0
        while m:
            b = m & -m
            v = b.bit_length() - 1
            m ^= b
            d = (adj[v] & mask).bit_count()
            if d <= 1:
                found = v
                fd = d
                break
        if found < 0:
            break
        taken += 1
        mask &= ~(BIT[found] | (adj[found] & mask if fd else 0))
        if not mask:
            return taken
    total = taken
    rest = mask
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        while frontier:
            nb = 0
            f = frontier
            while f:
                b = f & -f
                f ^= b
                nb |= adj[b.bit_length() - 1]
            frontier = nb & rest & ~comp
            comp |= frontier
        rest &= ~comp
        verts = []
        mm = comp
        while mm:
            b = mm & -mm
            verts.append(b.bit_length() - 1)
            mm ^= b
        cn = len(verts)
        if cn == 1:
            total += 1
            continue
        pos = {v: i for i, v in enumerate(verts)}
        ladj = [0] * cn
        for i, v in enumerate(verts):
            mm = adj[v] & comp
            lm = 0
            while mm:
                b = mm & -mm
                mm ^= b
                lm |= BIT[pos[b.bit_length() - 1]]
            ladj[i] = lm
        if use_bbmc and cn > 22:
            total += mis_bbmc(ladj, cn, True)
        else:
            total += mis_branch(ladj, (1 << cn) - 1)
    return total


def cover_size(adj, n):
    if n == 0:
        return 0
    edges2 = 0
    for a in adj:
        edges2 += a.bit_count()
    if edges2 == 0:
        return 0
    avg = edges2 / n
    if n <= 22 or avg < 3.6:
        mis = mis_kernel(adj, n, False)
    elif avg < 9.0:
        mis = mis_kernel(adj, n, True)
    else:
        mis = mis_bbmc(adj, n, False)
    return n - mis


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    t = nums[0]
    idx = 1
    out = []
    bit = BIT
    for _ in range(t):
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        end = idx + 2 * m
        it = iter(nums[idx:end])
        idx = end
        for u, v in zip(it, it):
            adj[u] |= bit[v]
            adj[v] |= bit[u]
        out.append(str(cover_size(adj, n)))
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    if os.path.isdir(in_dir):
        for fn in sorted(os.listdir(in_dir)):
            if fn.endswith(".in"):
                name = fn
                break
    if name is None:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))
        return
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
        fh.write(solve(data))


if __name__ == "__main__":
    main()
