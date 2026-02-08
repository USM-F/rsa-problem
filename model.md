Problem definition

We use G = (V, E) to denote the directed graph of the optical fiber network (arcs may exist in both directions).
A set of frequency slots {0, 1, …, F−1} is given.

Let D denote the set of demands, where each demand corresponds to a connection request.
Each demand d ∈ D is defined by a triple:

s(d) — source node
t(d) — destination node
w(d) ∈ ℤ⁺ — number of frequency slots (FS) required

The RSA problem consists in establishing a lightpath for each demand such that lightpaths do not overlap.

Formally, each demand d ∈ D must be assigned:
- a directed path in G from s(d) to t(d),
- a contiguous interval of w(d) frequency slots in [0, F−1],

such that if two demands share at least one arc, their assigned slot intervals are disjoint.

Remark. Guard bands are not explicitly modeled. They can be incorporated by extending demand widths w(d) and/or the total spectrum size F.

--------------------------------------------------------------------
ILP node–link formulation (arc-based ordering, correct activation)
--------------------------------------------------------------------

Decision variables

y_{d,e} ∈ {0,1}
Equals 1 if arc e ∈ E is used by demand d, 0 otherwise.

l_d ∈ {0, …, F − w(d)}
Leftmost frequency slot assigned to demand d.

o_{d,d',e} ∈ {0,1} for d < d', e ∈ E
Ordering variable on a specific arc:
o_{d,d',e} = 1 means “d is placed below d' on arc e”:
l_d + w(d) ≤ l_{d'} (when both demands use e).

c ∈ {0, …, F}
Maximum used spectrum size (upper envelope):
c ≥ l_d + w(d) for all d.

Constraints

1) Flow conservation (unsplittable unit flow; cycles are discouraged via objective and optionally eliminated via degree constraints)

For all v ∈ V, d ∈ D:

∑_{e ∈ δ⁻(v)} y_{d,e} − ∑_{e ∈ δ⁺(v)} y_{d,e} =
    −1  if v = s(d)
     1  if v = t(d)
     0  otherwise


2) Optional degree constraints (simple path; improves performance and eliminates cycles)

For each demand d:
- no incoming arcs at s(d) and exactly one outgoing arc at s(d)
- no outgoing arcs at t(d) and exactly one incoming arc at t(d)
- for v ≠ s(d), t(d): at most one incoming and at most one outgoing arc


3) Spectrum non-overlap on every arc (Big-M activation by y)

For all arcs e ∈ E and all demand pairs d < d':

l_d + w(d) ≤ l_{d'} + F · (1 − o_{d,d',e}) + F · (2 − y_{d,e} − y_{d',e})
l_{d'} + w(d') ≤ l_d + F · o_{d,d',e} + F · (2 − y_{d,e} − y_{d',e})

If y_{d,e} = y_{d',e} = 1, then exactly one ordering must hold, so intervals do not overlap.
If at least one of y_{d,e}, y_{d',e} is 0, the constraints are relaxed.


4) Spectrum envelope

For all d ∈ D:
l_d + w(d) ≤ c


Objective

Minimize c (spectrum usage).
Optionally add a secondary objective to minimize total number of used arcs (sum y_{d,e}) to break symmetry and remove cycles.
In implementation we use a lexicographic-safe weighted sum:
minimize  (|D|·|E| + 1)·c + ∑_{d,e} y_{d,e}