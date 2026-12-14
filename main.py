#!/usr/bin/env python3
"""Minimum Vertex Cover: fast exact graph kernel.

Reads one batch from /input/<id>.in (the only file in /input) and writes
one answer per graph to /output/<id>.out: the size of a minimum vertex
cover.  Input: T, then per graph "N M" and M edge lines "u v"
(1 <= T <= 64, 1 <= N <= 40, edges may repeat in either order).

Method
------
For every graph, cover = N - alpha, where alpha is the size of a maximum
independent set.  An independent set of G is a clique of the complement
graph, so each connected component is solved as a maximum-clique problem
on its complement with a bitset branch-and-bound:

* candidates are a Python-int bitmask, so intersections are single
  machine-level big-int ANDs;
* a greedy colouring of the candidate set gives the classic Tomita
  upper bound (a clique needs distinct colours), and vertices are
  branched on in reverse colour order, pruning as soon as
  depth + colour can no longer beat the incumbent;
* a greedy max-degree clique seeds the incumbent before branching;
* isolated vertices never enter a cover, and disconnected components
  are solved separately and summed, which collapses structured inputs.

Duplicate edges disappear into the adjacency bitmasks for free.
Python 3.13, standard library only, deterministic.
"""

import os


def max_clique(adj, n):
    """Size of a maximum clique; adj[v] is v's neighbour bitmask."""
    # Greedy incumbents, two seeds: repeatedly take the candidate of
    # largest (resp. smallest) degree inside the remaining candidate
    # set.  The two walks usually land on different cliques, and the
    # larger one prunes the branch-and-bound below much harder.
    best = 0
    for largest in (True, False):
        cand = (1 << n) - 1
        size = 0
        while cand:
            pick, pick_deg = -1, -1 if largest else n + 1
            rest = cand
            while rest:
                bit = rest & -rest
                v = bit.bit_length() - 1
                deg = (adj[v] & cand).bit_count()
                if (deg > pick_deg) if largest else (deg < pick_deg):
                    pick, pick_deg = v, deg
                rest ^= bit
            size += 1
            cand &= adj[pick]
        if size > best:
            best = size

    def expand(cand, depth):
        nonlocal best
        # Greedy colouring: order[] lists vertices colour class by
        # colour class, colours[] is non-decreasing along it, and any
        # clique inside cand has at most colours[-1] vertices.  More
        # strongly, the clique reachable through order[i] (using only
        # order[0..i]) has at most colours[i] vertices.
        order = []
        colours = []
        colour = 0
        pool = cand
        while pool:
            colour += 1
            avail = pool
            while avail:
                bit = avail & -avail
                v = bit.bit_length() - 1
                order.append(v)
                colours.append(colour)
                pool ^= bit
                avail ^= bit
                avail &= ~adj[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = order[i]
            nxt = cand & adj[v]
            if nxt:
                expand(nxt, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            cand ^= 1 << v

    expand((1 << n) - 1, 0)
    return best


def component_cover(verts, adj):
    """Minimum cover of one connected component (verts: list of ids)."""
    m = len(verts)
    if m == 1:
        return 0
    # Complement adjacency, relabelled 0..m-1.
    comp = [0] * m
    for i, u in enumerate(verts):
        au = adj[u]
        mask = 0
        for j, v in enumerate(verts):
            if i != j and not (au >> v) & 1:
                mask |= 1 << j
        comp[i] = mask
    return m - max_clique(comp, m)


def graph_cover(n, adj):
    """Minimum vertex cover size of the graph given by bitmask adjacency."""
    seen = 0
    total = 0
    for start in range(n):
        if not adj[start] or (seen >> start) & 1:
            continue  # isolated vertices are never in a minimum cover
        # Flood-fill one connected component with bitmask frontier steps.
        comp_mask = 1 << start
        frontier = comp_mask
        while frontier:
            nxt = 0
            rest = frontier
            while rest:
                bit = rest & -rest
                nxt |= adj[bit.bit_length() - 1]
                rest ^= bit
            frontier = nxt & ~comp_mask
            comp_mask |= frontier
        seen |= comp_mask
        verts = []
        rest = comp_mask
        while rest:
            bit = rest & -rest
            verts.append(bit.bit_length() - 1)
            rest ^= bit
        total += component_cover(verts, adj)
    return total


def solve(data):
    nums = list(map(int, data.split()))
    pos = 1
    answers = []
    for _ in range(nums[0]):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(graph_cover(n, adj)))
    return "\n".join(answers) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if len(names) != 1:
        raise SystemExit(f"expected exactly one .in file in {in_dir}, got {names}")
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    out = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as f:
        f.write(out)


if __name__ == "__main__":
    main()
