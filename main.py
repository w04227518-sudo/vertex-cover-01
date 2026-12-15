"""Exact minimum vertex cover sizes for batches of graphs (N <= 40).

A minimum vertex cover is the complement of a maximum independent set, so
each connected component is answered one of two exact ways, whichever fits
its shape:

* bipartite components (trees, grids, crowns, complete bipartite, ...) by
  Koenig's theorem -- the answer is the size of a maximum matching;
* every other component by a colour-bounded branch-and-bound search for a
  maximum clique in the complement graph, over Python-integer bitmasks
  (Tomita-style colour sorting prunes any branch whose colour bound cannot
  beat the incumbent clique).

Input contract: read the sole batch file /input/<id>.in and write one
integer per line to /output/<id>.out.  When /input holds no batch (the
public sample check), fall back to stdin/stdout.
"""

import os
import sys


def split_components(adj, alive):
    """Yield each connected component of ``alive`` as a vertex bitmask."""
    while alive:
        seed = alive & -alive
        comp = seed
        frontier = seed
        alive ^= seed
        while frontier:
            reached = 0
            f = frontier
            while f:
                bit = f & -f
                reached |= adj[bit.bit_length() - 1]
                f ^= bit
            frontier = reached & alive
            comp |= frontier
            alive ^= frontier
        yield comp


def two_colour(adj, comp):
    """(left, right) masks if ``comp`` is bipartite, else None.

    Bitset breadth-first search, one whole layer at a time; an edge inside
    a layer (a neighbour already coloured with the layer's own colour)
    proves the component is not bipartite.
    """
    left = comp & -comp
    right = 0
    seen = left
    frontier = left
    on_left = True
    while frontier:
        reached = 0
        f = frontier
        while f:
            bit = f & -f
            reached |= adj[bit.bit_length() - 1]
            f ^= bit
        reached &= comp
        if reached & (left if on_left else right):
            return None
        frontier = reached & ~seen
        if on_left:
            right |= frontier
        else:
            left |= frontier
        seen |= frontier
        on_left = not on_left
    return left, right


def maximum_matching(adj, left, right):
    """Size of a maximum bipartite matching (augmenting paths, bitmask rows).

    Left vertices are tried in increasing degree order, which keeps the
    augmenting-path search short on the sparse side.
    """
    partner = [-1] * len(adj)

    def augment(v, visited):
        nbrs = adj[v] & right & ~visited
        while nbrs:
            bit = nbrs & -nbrs
            u = bit.bit_length() - 1
            nbrs ^= bit
            visited |= bit
            if partner[u] < 0 or augment(partner[u], visited):
                partner[u] = v
                return True
        return False

    order = []
    m = left
    while m:
        bit = m & -m
        v = bit.bit_length() - 1
        order.append(((adj[v] & right).bit_count(), v))
        m ^= bit
    order.sort()
    matched = 0
    for _, v in order:
        if augment(v, 0):
            matched += 1
    return matched


def complement_clique(adj, comp, verts):
    """Size of a maximum clique in the complement of the component.

    That is the size of a maximum independent set of the original graph.
    Greedy cliques from both label directions seed the incumbent; the
    search then branches on the last vertex of a greedy colouring of the
    candidate set, pruning whenever depth + colour cannot beat it.
    """
    cadj = [0] * len(adj)
    for v in verts:
        cadj[v] = comp & ~adj[v] & ~(1 << v)

    best = 0
    for seq in (verts, verts[::-1]):
        clique = 0
        size = 0
        for v in seq:
            if cadj[v] & clique == clique:
                clique |= 1 << v
                size += 1
        if size > best:
            best = size

    def colour_sort(cands):
        order = []
        colours = []
        colour = 0
        while cands:
            colour += 1
            avail = cands
            while avail:
                bit = avail & -avail
                v = bit.bit_length() - 1
                order.append(v)
                colours.append(colour)
                cands ^= bit
                avail &= ~cadj[v]
                avail ^= bit
        return order, colours

    def expand(depth, order, colours):
        nonlocal best
        pool = 0
        for v in order:
            pool |= 1 << v
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = order[i]
            pool ^= 1 << v
            nxt = pool & cadj[v]
            if nxt:
                sub_order, sub_colours = colour_sort(nxt)
                expand(depth + 1, sub_order, sub_colours)
            elif depth + 1 > best:
                best = depth + 1

    order, colours = colour_sort(comp)
    expand(0, order, colours)
    return best


def component_cover(adj, comp):
    size = comp.bit_count()
    if size < 3:
        return size - 1
    sides = two_colour(adj, comp)
    if sides is not None:
        left, right = sides
        if left.bit_count() > right.bit_count():
            left, right = right, left
        return maximum_matching(adj, left, right)
    verts = []
    m = comp
    while m:
        bit = m & -m
        verts.append(bit.bit_length() - 1)
        m ^= bit
    return size - complement_clique(adj, comp, verts)


def graph_cover(n, adj):
    alive = 0
    for v in range(n):
        if adj[v]:
            alive |= 1 << v
    total = 0
    for comp in split_components(adj, alive):
        total += component_cover(adj, comp)
    return total


def solve_batch(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    pos = 1
    answers = []
    append = answers.append
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        append(graph_cover(n, adj))
    return answers


def main():
    try:
        names = [name for name in os.listdir("/input") if name.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        text = "\n".join(map(str, solve_batch(data))) + "\n"
        os.makedirs("/output", exist_ok=True)
        with open("/output/" + name[:-3] + ".out", "w") as fh:
            fh.write(text)
    else:
        answers = solve_batch(sys.stdin.buffer.read())
        if answers:
            sys.stdout.write("\n".join(map(str, answers)) + "\n")


if __name__ == "__main__":
    main()
