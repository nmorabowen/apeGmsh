"""Oracle for slice #3544: what a part, a group and a label hold after an operation.

    PYTHONPATH=<copy>/src python oracle.py [--out FILE] [--only TEXT] [--no-load]
    ...  --random 40 [--seed 0]     random models instead (the sizes must add up)
    ...  --joined 200 [--seed 0]    random boxes, plates and bars that are joined
                                    first; then single ones are cut, fused, ...
    ...         --steps slice fragment conformal    of these only
    ...  --bare FILE                nothing named: writes the tags after every
                                    operation; the file of main and that of a
                                    branch must be the same

It is map_oracle.py with the models, operations and single cases of
follow_oracle.py, follow/extra.py and follow/rand.py that it lacked, and the
cases that failed when each oracle was run on the other prototype.

The right value for a part (card, rules 1 and 10): its sides are what the sides
it had became.  So a slice adds no cut face to it.  After a cut, an intersect or
a fuse they are the boundary of the part as it is now.

It knows nothing of the mechanism.  Every shape is a set of points with its own
``inside()``; an entity of the model is a piece of the side of a shape if points
sampled in it lie on that side.  So the right value is that of the live entities
that lie on the sides of the old shape and bound what the shape became.
"""
import argparse, itertools, math, os, subprocess, sys, time, traceback, warnings
os.environ.setdefault("LADRUNO_OPENSEES_QUIET", "1")
EPS = 1e-4
SIGNS = list(itertools.product((-1, 1), repeat=3))


# ---------------------------------------------------------------- shapes
class Solid:
    """Union of axis-aligned boxes (x, y, z, dx, dy, dz) less others."""
    dim = 3

    def __init__(self, *plus, minus=()):
        self.plus, self.minus = plus, minus

    def _in(self, p):
        def in_box(b):
            return all(b[i] < p[i] < b[i] + b[i + 3] for i in range(3))
        return any(map(in_box, self.plus)) and not any(map(in_box, self.minus))

    def stratum(self, p):
        """Dimension of the finest side that p lies on; 9 outside."""
        o = {s: self._in([p[i] + EPS * s[i] * (1 + .01 * i) for i in range(3)])
             for s in SIGNS}
        if not any(o.values()):
            return 9
        flip = lambda s, i: tuple(-c if j == i else c for j, c in enumerate(s))
        return 3 - sum(any(o[s] != o[flip(s, i)] for s in SIGNS) for i in range(3))

    def points(self):
        out = []
        for b in self.plus:
            out += [p for f in itertools.product((.07, .23, .52, .81, .96), repeat=3)
                    if self._in(p := [b[i] + b[i + 3] * f[i] for i in range(3)])]
        return out


class Plate(Solid):
    """The same in the plane z = z0."""
    dim = 2

    def __init__(self, *plus, minus=(), z=0.):
        lift = lambda r: (r[0], r[1], z - 1, r[2], r[3], 2)
        super().__init__(*map(lift, plus), minus=tuple(map(lift, minus)))
        self.z = z

    def stratum(self, p):
        if abs(p[2] - self.z) > 1e-6:
            return 9
        s = super().stratum(p)
        return s if s == 9 else s - 1

    def points(self):
        return [[x, y, self.z] for x, y, _ in super().points()]


class Bar:
    dim = 1

    def __init__(self, a, b):
        self.a, self.b = a, b

    def stratum(self, p):
        d = [q - r for q, r in zip(self.b, self.a)]
        L2 = sum(c * c for c in d)
        s = sum((x - r) * c for x, r, c in zip(p, self.a, d)) / L2
        off = math.dist(p, [r + s * c for r, c in zip(self.a, d)])
        if off > 1e-6 or not -1e-6 < s < 1 + 1e-6:
            return 9
        return 0 if min(abs(s), abs(1 - s)) < 1e-6 else 1

    def points(self):
        return [[r + f * (q - r) for q, r in zip(self.b, self.a)]
                for f in (.07, .23, .52, .81, .96)]


class Cylinder:
    """Upright."""
    dim = 3

    def __init__(self, x, y, z, h, r):
        self.c, self.z, self.h, self.r = (x, y), z, h, r

    def stratum(self, p):
        dx, dy = p[0] - self.c[0], p[1] - self.c[1]
        rho = math.hypot(dx, dy)
        lo, hi = self.z, self.z + self.h
        t = 1e-5
        if rho > self.r + t or not lo - t < p[2] < hi + t:
            return 9
        cap, wall = min(abs(p[2] - lo), abs(p[2] - hi)) < t, abs(rho - self.r) < t
        seam = wall and dx > 0 and abs(dy) < t
        return 3 - cap - wall - seam

    def points(self):
        return [[self.c[0] + a * self.r, self.c[1] + b * self.r, self.z + f * self.h]
                for a, b in ((0.01, 0.02), (.6, .1), (-.6, .2), (.1, -.7), (0, .8))
                for f in (.07, .4, .9)]


def make(g, shape):
    geo = g.model.geometry
    if isinstance(shape, Cylinder):
        return 3, geo.add_cylinder(*shape.c, shape.z, 0, 0, shape.h, shape.r)
    if isinstance(shape, Bar):
        import gmsh
        a, b = (geo.add_point(*p) for p in (shape.a, shape.b))
        return 1, geo.add_line(a, b)
    if isinstance(shape, Plate):
        x, y, _, dx, dy, _ = shape.plus[0]
        return 2, geo.add_rectangle(x, y, shape.z, dx, dy)
    if len(shape.plus) == 1 and not shape.minus:
        return 3, geo.add_box(*shape.plus[0])
    # an L: its outline, extruded
    import gmsh
    occ = gmsh.model.occ
    (x, y, z, dx, dy, dz), (nx, ny, *_) = shape.plus[0], shape.minus[0]
    pts = [(x, y), (x + dx, y), (x + dx, ny), (nx, ny), (nx, y + dy), (x, y + dy)]
    p = [occ.addPoint(*q, z) for q in pts]
    l = [occ.addLine(a, b) for a, b in zip(p, p[1:] + p[:1])]
    f = occ.addPlaneSurface([occ.addCurveLoop(l)])
    v = [t for d, t in occ.extrude([(2, f)], 0, 0, dz) if d == 3][0]
    occ.synchronize()
    return 3, v


MODELS = {
    # the two of the card: 6 / 3 and 4 / 3
    "solids": (Solid((0, 0, 0, 1, 1, 1)), Solid((0, 0, 1, 1, 1, .25))),
    "plates": (Plate((0, 0, 1, 1)), Plate((1, 0, .5, 1))),
    "slab+box": (Solid((0, 0, 0, 2, 2, 1)), Solid((.5, .5, 1, 1, 1, 1))),
    "slab+cyl": (Solid((0, 0, 0, 2, 2, 1)), Cylinder(1, 1, 1, 1, .4)),
    "slab+bar": (Plate((0, 0, 4, 4)), Bar((1, 1, 0), (3, 1, 0))),
    "ell+box": (Solid((0, 0, 0, 2, 2, 1), minus=((1, 1, -1, 5, 5, 5),)),
                Solid((1, 1, 0, 1, 1, 1))),
    "overlap": (Solid((0, 0, 0, 1, 1, 1)), Solid((.5, .3, .2, 1, 1, 1))),
    "plates over": (Plate((0, 0, 2, 2)), Plate((1, 1, 2, 2))),
    "frame": (Bar((0, 0, 0), (4, 0, 0)), Bar((2, 0, 0), (2, 0, 3))),
    "small": (Solid((0, 0, 0, 10, 10, 1)), Solid((4, 4, 1, .2, .2, 1))),
    "solid+bar": (Solid((0, 0, 0, 4, 2, 1)), Bar((.3, 1, .5), (3.7, 1, .5))),
    "solid+plate": (Solid((0, 0, 0, 4, 2, 1)), Plate((.5, .5, 3, 1), z=.5)),
    "solid+shell": (Solid((0, 0, 0, 2, 2, 1)), Plate((.5, .5, 1, 1), z=1.)),
}
#: B lies in A
HOSTED = {"slab+bar", "solid+bar", "solid+plate"}


# ---------------------------------------------------------------- operations
def _cut_by_surface(g, a, b):
    s = g.model.geometry.add_rectangle(-9, -9, .4, 20, 20)
    g.model.geometry.cut_by_surface([a[1]], s, keep_surface=False)


def _cut_by_plane(g, a, b):
    s = g.model.geometry.add_axis_cutting_plane("x", offset=.4)
    g.model.geometry.cut_by_plane([a[1]], s, keep_plane=False)


def _slice_b(g, a, b):
    g.parts.fragment_all()
    for t in list(g.labels.entities(f"lB{b[0]}", dim=b[0])):
        g.model.geometry.slice(t, axis="x", offset=2., dim=b[0])


def _move_all(g, a, b):
    import gmsh
    g.parts.fragment_all()
    # the host first and then what lies in it, all in one call
    g.model.transforms.translate(sorted(free_shapes(), reverse=True), 7, 0, 0)


def _top(a, b):
    return max(a[0], b[0])


#: name -> (what it does, where a point of the shape goes, kind)
FWD = {
    "translate A": lambda p: (p[0] + 7, p[1], p[2]),
    "edit.translate A": lambda p: (p[0] + 7, p[1], p[2]),
    "rotate A": lambda p: (-p[1], p[0], p[2]),
    "mirror A": lambda p: (-6 - p[0], p[1], p[2]),
    "scale A": lambda p: (2 * p[0] - 20, 2 * p[1], 2 * p[2]),
    "fragment+translate A": lambda p: (p[0] + 7, p[1], p[2]),
    "fragment, move all": lambda p: (p[0] + 7, p[1], p[2]),
}
OPS = {
    "parts.fragment_all()": lambda g, a, b: g.parts.fragment_all(),
    "parts.fragment_all(dim=top)": lambda g, a, b: g.parts.fragment_all(dim=_top(a, b)),
    "parts.fragment_pair": lambda g, a, b: g.parts.fragment_pair("A", "B"),
    "boolean.fragment": lambda g, a, b: g.model.boolean.fragment([a], [b], dim=a[0]),
    "make_conformal(dims=[top])": lambda g, a, b: g.model.queries.make_conformal(
        dims=sorted({a[0], b[0]})),
    "remove_duplicates": lambda g, a, b: g.model.queries.remove_duplicates(),
    "slice x=0.4": lambda g, a, b: g.model.geometry.slice(axis="x", offset=.4),
    "slice A x=0.4": lambda g, a, b: g.model.geometry.slice([a[1]], axis="x", offset=.4, dim=a[0]),
    "fragment, slice A": lambda g, a, b: (
        g.parts.fragment_all(), g.model.geometry.slice(f"lA{a[0]}", axis="x", offset=.4, dim=a[0])),
    "fragment, slice all": lambda g, a, b: (
        g.parts.fragment_all(), g.model.geometry.slice(axis="x", offset=.4)),
    "fragment, slice B": _slice_b,
    "cut_by_plane A": _cut_by_plane,
    "cut_by_surface A": _cut_by_surface,
    "cut A-B": lambda g, a, b: g.model.boolean.cut([a], [b], dim=a[0]),
    "cut A-B, B kept": lambda g, a, b: g.model.boolean.cut(
        [a], [b], dim=a[0], remove_tool=False),
    "intersect": lambda g, a, b: g.model.boolean.intersect([a], [b], dim=a[0]),
    "fuse": lambda g, a, b: g.model.boolean.fuse([a], [b], dim=a[0]),
    "fuse_group": lambda g, a, b: g.parts.fuse_group(["A", "B"], label="A"),
    "remove B": lambda g, a, b: g.model.queries.remove([b], recursive=True),
    "translate A": lambda g, a, b: g.model.transforms.translate([a], 7, 0, 0),
    "edit.translate A": lambda g, a, b: g.parts.get("A").edit.translate(7, 0, 0),
    "rotate A": lambda g, a, b: g.model.transforms.rotate([a], math.pi / 2),
    "mirror A": lambda g, a, b: g.model.transforms.mirror([a], 1, 0, 0, 3),
    "scale A": lambda g, a, b: g.model.transforms.scale([a], 2, 2, 2, cx=20),
    "fragment+translate A": lambda g, a, b: (
        g.parts.fragment_all(), g.model.transforms.translate(f"lA{a[0]}", 7, 0, 0)),
    "fragment, move all": _move_all,
}
#: no shape may lie twice in the model after these
ONCE = {o for o in OPS if "fragment" in o or o == "remove_duplicates" or "conformal" in o}
#: every side has a successor, so these say nothing (rule 3)
SILENT = {o for o in OPS if "cut A" not in o and "fuse" not in o and o not in ("intersect", "remove B")}
#: the loads are summed here only: every sum builds a FEMData
LOADS = {"solids", "plates"}
NO_LOADS = {"make_conformal(dims=[top])", "slice A x=0.4", "cut_by_surface A", "edit.translate A",
            "rotate A", "mirror A", "scale A", "remove B", "fragment, move all"}
SOLIDS_ONLY = {"cut_by_plane A", "cut_by_surface A"}
SAME_DIM = {"cut A-B", "cut A-B, B kept", "intersect", "fuse", "fuse_group"}


# ---------------------------------------------------------------- measuring
def size(e):
    import gmsh
    try:
        return abs(gmsh.model.occ.getMass(*e)) if e[0] else 1.
    except Exception:       # only Gmsh has it
        return math.nan


def samples(e):
    """Points in the entity, not near its ends."""
    import gmsh
    d, t = e
    if d == 0:
        return [gmsh.model.getValue(0, t, [])]
    if d == 1:
        (lo,), (hi,) = gmsh.model.getParametrizationBounds(1, t)
        return [gmsh.model.getValue(1, t, [lo + (hi - lo) * f]) for f in (.13, .37, .61, .83)]
    (u0, v0), (u1, v1) = gmsh.model.getParametrizationBounds(2, t)
    out = []
    for f, h in itertools.product((.03, .11, .29, .48, .53, .72, .91, .97), repeat=2):
        uv = [u0 + (u1 - u0) * f, v0 + (v1 - v0) * h]
        if gmsh.model.isInside(2, t, uv, True):
            out.append(gmsh.model.getValue(2, t, uv))
    return out


def closure(tops):
    import gmsh
    out, front = set(tops), set(tops)
    while front:
        front = {(d - 1, int(b)) for d, t in front if d
                 for b in gmsh.model.getAdjacencies(d, t)[1]} - out
        out |= front
    return out


def _in(e, p):
    import gmsh
    b = gmsh.model.occ.getBoundingBox(*e)       # isInside() projects on a face
    return all(b[i] - 1e-5 < p[i] < b[i + 3] + 1e-5 for i in range(3)) and gmsh.model.isInside(*e, list(p))


def _within(e, shape, back):
    """Whether what is in e is in the shape; None if no point was found."""
    import gmsh
    if e[0] < 3:
        pts = samples(e)
    else:
        b = gmsh.model.occ.getBoundingBox(*e)
        pts = [p for f in itertools.product((.06, .2, .35, .53, .68, .83, .95), repeat=3)
               if gmsh.model.isInside(*e, p := [b[i] + (b[i + 3] - b[i]) * f[i] for i in range(3)])]
    return all(shape.stratum(back(p)) == shape.dim for p in pts) if pts else None


def right(shape, back, fused, other=None, gone=False):
    """dim -> live entities that lie on the sides of the old shape; and the
    boundary of what the shape is now."""
    import gmsh
    pts = shape.points()
    fwd = back[0]
    tops = [e for e in gmsh.model.getEntities(shape.dim)
            if (any(_in(e, fwd(p)) for p in pts) if fused
                else _within(e, shape, back[1]))]
    if gone:
        return {}, {}, []
    near = closure(tops) if tops else set(gmsh.model.getEntities())
    sides = {}
    for d in range(shape.dim):
        sides[d] = {e for e in near if e[0] == d and all(
            shape.stratum(back[1](p)) <= d for p in samples(e))}
        if not tops and other:      # a tool: not the sides that another shape had
            sides[d] = {e for e in sides[d] if not all(other.stratum(p) <= d for p in samples(e))}
    sides[shape.dim] = set(tops)
    now = {shape.dim: set(tops)}
    if tops:
        outer = {(d, abs(t)) for d, t in gmsh.model.getBoundary(tops, combined=True, oriented=False)} \
            if shape.dim else set()
        for d in range(shape.dim):
            now[d] = {e for e in closure(outer) if e[0] == d}
    return sides, now, tops


INVERSE = {
    "translate A": lambda p: (p[0] - 7, p[1], p[2]),
    "edit.translate A": lambda p: (p[0] - 7, p[1], p[2]),
    "rotate A": lambda p: (p[1], -p[0], p[2]),
    "mirror A": lambda p: (-6 - p[0], p[1], p[2]),
    "scale A": lambda p: ((p[0] + 20) / 2, p[1] / 2, p[2] / 2),
    "fragment+translate A": lambda p: (p[0] - 7, p[1], p[2]),
    "fragment, move all": lambda p: (p[0] - 7, p[1], p[2]),
}


def free_shapes():
    """The shapes that bound no other."""
    import gmsh
    return [e for e in gmsh.model.getEntities()
            if e[0] == 3 or e[0] and not len(gmsh.model.getAdjacencies(*e)[0])]


def differ():
    """What Gmsh and OCC do not both have, or not at the same place: Gmsh meshes
    its own copy, and does not read a shape again whose tag stays."""
    import gmsh
    live, occ = set(gmsh.model.getEntities()), set(gmsh.model.occ.getEntities())
    box = lambda m, e: m.getBoundingBox(*e)
    return (live ^ occ) | {e for e in live & occ if max(
        abs(a - b) for a, b in zip(box(gmsh.model, e), box(gmsh.model.occ, e))) > 1e-3}


def names_of(g, model):
    """Draw the model and name the sides of its shapes, three times."""
    import gmsh
    got = {}
    for who, shape in zip("AB", MODELS[model]):
        with g.parts.part(who):
            got[who] = make(g, shape)
        for d in range(shape.dim + 1):
            tags = [t for k, t in closure([got[who]]) if k == d]
            g.physical.add(d, tags, name=f"g{who}{d}")
            g.labels.add(d, tags, f"l{who}{d}")
    return got


def held(g, who, d):
    """The tags of the group, the label and the part, or why not."""
    out = []
    pg = g.physical.get_tag(d, f"g{who}{d}")
    out.append(None if pg is None else [int(t) for t in g.physical.get_entities(d, pg)])
    try:
        out.append([int(t) for t in g.labels.entities(f"l{who}{d}", dim=d)])
    except KeyError:
        out.append(None)
    try:
        out.append(list(g.parts.get(who).entities.get(d, [])))
    except KeyError:
        out.append(None)
    return out


def fmt(x):
    return "gone" if x is None else f"{x:.4g}"


def case(model, op, load=True):
    """One line per shape and dimension."""
    import gmsh
    from apeGmsh import apeGmsh
    A, B = MODELS[model]
    if model in ("overlap", "plates over") and op == "fragment+translate A":
        return []       # they share a piece, which goes with A
    if op == "fragment, slice B" and model not in HOSTED:
        return []
    if op == "fragment, move all" and A.dim < 2:
        return []
    if op in SOLIDS_ONLY and A.dim < 3 or op in SAME_DIM and A.dim != B.dim:
        return []
    g = apeGmsh(model_name="m", verbose=False)
    g.begin()
    rows = []
    try:
        got = names_of(g, model)
        drawn = {who: size(got[who]) for who in "AB"}
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            try:
                OPS[op](g, got["A"], got["B"])
            except Exception as x:
                return [f"** {model} | {op} | RAISED {type(x).__name__}: {str(x)[:110]}"]
        told = [str(w.message) for w in told if "not tracked" not in str(w.message)]
        n_warn = len(told)
        live = set(gmsh.model.getEntities())
        ghosts = differ()
        same = lambda p: p
        meshed = False
        both = [right(s, (same, same), True)[1] for s in (A, B)] if op == "fuse_group" else []
        for who, shape in (("A", A), ("B", B)):
            goes = (who == "A" or op == "fragment, move all" or model in HOSTED | {"solid+shell"}
                    and op in ("fragment+translate A",)
                    or model in HOSTED and False)
            back = ((FWD[op], INVERSE[op]) if goes and op in FWD else (same, same))
            sides, now, tops = right(shape, back, op.startswith("fuse"), B if who == "A" else A, op == "remove B" and who == "B")
            laid = sum(map(size, tops))
            if op in ONCE and laid > drawn[who] * 1.001:
                rows.append([f"{model} | {op} | {who} lies twice: {fmt(laid)} in the model, {fmt(drawn[who])} drawn", "WRONG twice"])
            if both:
                now = {d: both[0].get(d, set()) | both[1].get(d, set()) for d in range(shape.dim + 1)}
            for d in range(shape.dim, -1, -1):
                want = sum(map(size, sides.get(d, ())))
                want_now = sum(map(size, now.get(d, ())))
                hs = held(g, who, d)
                cells, bad = [], []
                for kind, tags in zip(("group", "label", "part"), hs):
                    if kind == "part" and op == "fuse_group" and who == "B":
                        continue        # it is in A now
                    w = want
                    exact = sides.get(d, set())
                    if kind == "part" and (op in SAME_DIM or not tops):
                        w, exact = want_now, now.get(d, set())
                    if tags is None:
                        cells.append(f"{kind} gone")
                        if w > 1e-9:
                            bad.append(kind)
                        continue
                    es = [(d, t) for t in tags]
                    dead = [e for e in es if e not in live]
                    twice = len(es) - len(set(es))
                    s = sum(size(e) for e in es if e in live)
                    c = f"{kind} {fmt(s)}"
                    if dead:
                        c += f" ({len(dead)} dead)"
                    if twice:
                        c += f" ({twice} twice)"
                    wrong = not abs(s - w) <= 1e-3 * max(w, 1) or dead or twice
                    if not wrong and set(es) != exact:
                        c += " (right size, other entities)"
                        wrong = True
                    if wrong:
                        bad.append(kind)
                    cells.append(c)
                r = fmt(want) + (f"; part {fmt(want_now)}" if op in SAME_DIM or not tops else "")
                line = f"{model} | {op} | {who} dim {d} | right {r} | " + ", ".join(cells)
                rows.append([line, "WRONG " + "/".join(bad) if bad else "ok"])
                # the load, on the plain mesh
                if load and 0 < d < shape.dim and model in LOADS and op not in NO_LOADS:
                    if not meshed:
                        meshed = True
                        g.mesh.sizing.set_global_size(.8)
                        gmsh.option.setNumber("General.Terminal", 0)
                        g.mesh.generation.generate(dim=max(A.dim, B.dim))
                    tot = []
                    for kind, target in (("group", {"pg": f"g{who}{d}"}),
                                         ("label", {"label": f"l{who}{d}"}),
                                         ("part", {"target": who})):
                        if kind == "part" and who == "B" and op == "fuse_group":
                            continue
                        g.loads.load_defs.clear()
                        try:
                            if d == 2:
                                g.loads.surface.traction(vector=(0, 0, -1.), **target)
                            else:
                                g.loads.line(magnitude=1., direction=(0, 0, -1.), **target)
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                fem = g.mesh.queries.get_fem_data(dim=max(A.dim, B.dim))
                            tot.append(f"{-sum((r.force_xyz or (0, 0, 0))[2] for r in fem.nodes.loads):.4g}")
                        except Exception as x:
                            tot.append(f"{type(x).__name__}")
                    g.loads.load_defs.clear()
                    rows[-1][0] += " | load " + "/".join(tot)
        if ghosts:
            rows.append([f"{model} | {op} | in Gmsh or in OCC only: {sorted(ghosts)[:6]}", "WRONG ghosts"])
        if n_warn and op in SILENT:
            rows.append([f"{model} | {op} | {n_warn} warnings, right none: {told[0][:120]}", "WRONG warnings"])
        tail = f" | {n_warn} warning(s)"
        return [f"{'  ' if s == 'ok' else '**'} {l}{tail if i == 0 else ''} | {s}" for i, (l, s) in enumerate(rows)]
    except Exception as x:
        return [f"** {model} | {op} | ORACLE FAILED {type(x).__name__}: {str(x)[:160]}",
                traceback.format_exc()[-700:]]
    finally:
        try:
            g._save_to = None
            gmsh.finalize()
        except Exception:
            pass


# ---------------------------------------------------------------- single rules
def _session():
    from apeGmsh import apeGmsh
    g = apeGmsh(model_name="m", verbose=False)
    g.begin()
    return g


def _held_size(g, name, d):
    try:
        return sum(size((d, t)) for t in g.labels.entities(name, dim=d))
    except KeyError:
        return None


def _all(d):
    import gmsh
    return gmsh.model.getEntities(d)


def _find(d, *at):
    import gmsh
    return [t for k, t in _all(d) if math.dist(gmsh.model.occ.getCenterOfMass(k, t), at) < 1e-6]


def r5_coincident(g):
    """a line on the edge of a plate that is cut elsewhere stays apart"""
    geo = g.model.geometry
    a = geo.add_rectangle(0, 0, 0, 4, 4); b = geo.add_rectangle(1, 1, 0, 1, 1)
    bar = geo.add_line(geo.add_point(0, 0, 0), geo.add_point(4, 0, 0))
    edge = [t for t in _find(1, 2, 0, 0) if t != bar][0]
    g.labels.add(1, [bar], "bar"); g.labels.add(1, [edge], "edge")
    g.model.boolean.fragment([(2, a)], [(2, b)], dim=2)
    x, y = g.labels.entities("bar", dim=1), g.labels.entities("edge", dim=1)
    return (len(x), len(y), set(x) == set(y)), (1, 1, False)


def r5_volume(g):
    """gravity on a part of two solids that overlap (card: -1.875)"""
    with g.parts.part("P"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1); g.model.geometry.add_box(.5, 0, 0, 1, 1, 1)
    g.parts.fragment_all()
    return sum(size((3, t)) for t in g.parts.get("P").entities[3]), 1.5


def r8_flush(g):
    """fuse of a box on a slab: the top of the slab holds what is left of it"""
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 2, 2, 1); b = geo.add_box(.5, .5, 1, 1, 1, 1)
    g.labels.add(2, _find(2, 1, 1, 1), "top"); g.labels.add(2, _find(2, .5, 1, 1.5), "wall")
    g.model.boolean.fuse([a], [b])
    return (_held_size(g, "top", 2), _held_size(g, "wall", 2)), (3., 1.)


def r9_names(g):
    """a label on the solids is there after remove_duplicates"""
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 1, 1, 1); b = geo.add_box(0, 0, 1, 1, 1, 1)
    g.labels.add(3, [a, b], "both"); g.physical.add(3, [a], name="PA")
    g.model.queries.remove_duplicates()
    pg = g.physical.get_tag(3, "PA")
    return (_held_size(g, "both", 3), pg and len(g.physical.get_entities(3, pg))), (2., 1)


def r11_face(g):
    """a part that is the face of a slab follows it, through two operations"""
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 2, 2, 1); b = geo.add_box(.5, .5, 1, 1, 1, 1)
    g.parts.register("F", [(2, _find(2, 1, 1, 1)[0])])
    g.parts.fragment_all(); g.model.geometry.slice(axis="x", offset=.8)
    inst = g.parts.get("F")
    made = g.parts._made_of(inst)
    return (sum(map(size, made)), sum(size((2, t)) for t in inst.entities[2])), (4., 4.)


def r11_moved(g):
    """... and through a move of its solid"""
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 2, 2, 1); geo.add_box(.5, .5, 1, 1, 1, 1)
    g.parts.register("F", [(2, _find(2, 1, 1, 1)[0])])
    g.model.transforms.translate([a], 0, 0, 5)
    import gmsh
    inst = g.parts.get("F")
    return [round(gmsh.model.occ.getCenterOfMass(2, t)[2], 6)
            for t in inst.entities[2] if (2, t) in gmsh.model.getEntities()], [6.]


def r12_reused(g):
    """a load on a removed part never loads the solid that got its tag"""
    geo = g.model.geometry
    with g.parts.part("P"):
        a = geo.add_box(0, 0, 0, 1, 1, 1)
    g.model.queries.remove(a, recursive=True)
    b = geo.add_box(5, 0, 0, 1, 1, 1)
    g.mesh.sizing.set_global_size(.6); g.mesh.generation.generate(dim=3)
    try:
        g.loads.surface.traction(vector=(0, 0, -1.), target="P")
        fem = g.mesh.queries.get_fem_data(dim=3)
        return f"loaded {sum(1 for _ in fem.nodes.loads)} nodes", "refused"
    except ValueError:
        return "refused", "refused"


def r13_import(g):
    """import_step(dedupe=True): the pieces of the imported box only"""
    import gmsh, tempfile
    geo = g.model.geometry
    b = geo.add_box(0, 0, 1, 1, 1, 1)
    f = os.path.join(tempfile.mkdtemp(), "box.step")
    gmsh.write(f); g.model.queries.remove(b, recursive=True)
    with g.parts.part("Old"):
        geo.add_box(0, 0, 0, 1, 1, 1)
    inst = g.parts.import_step(f, label="New", dedupe=True)
    s = lambda i: tuple(round(sum(size((d, t)) for t in i.entities.get(d, []) if (d, t) in _all(d)), 4) for d in (3, 2, 1, 0))
    return (s(inst), s(g.parts.get("Old"))), ((1, 6, 12, 8), (1, 6, 12, 8))


def _bar_in(g, dim, cut, pieces=1):
    import gmsh
    geo = g.model.geometry
    if dim == 2:
        host = 2, geo.add_rectangle(0, 0, 0, 4, 4)
    else:
        host = 3, geo.add_box(0, 0, -1, 4, 4, 2)
    with g.parts.part("Bar"):
        bar = geo.add_line(geo.add_point(1, 1, 0), geo.add_point(3, 1, 0))
    g.labels.add(1, [bar], "bar"); g.labels.add(host[0], [host[1]], "host")
    g.parts.fragment_all()
    bar = g.labels.entities("bar", dim=1)
    cut(g, bar)
    ins = g.parts.get("Bar").entities[1]
    emb = [int(t) for h in g.labels.entities("host", dim=host[0])
           for d, t in gmsh.model.mesh.getEmbedded(host[0], h) if d == 1]
    lying = [t for _, t in _all(1) if abs(gmsh.model.occ.getCenterOfMass(1, t)[1] - 1) < 1e-9
             and abs(gmsh.model.occ.getCenterOfMass(1, t)[2]) < 1e-9 and 1 < gmsh.model.occ.getCenterOfMass(1, t)[0] < 3]
    return (sum(size((1, t)) for t in ins if (1, t) in _all(1)), _held_size(g, "bar", 1),
            sum(size((1, t)) for t in lying), sorted(lying) == sorted(emb), _held_size(g, "host", host[0]),
            len(g.labels.entities("host", dim=host[0]))), \
        (2., 2., 2., True, 16. if dim == 2 else 32., pieces)


def r14_slab(g):
    """a bar in a plate, sliced alone: one bar in two pieces, in the plate"""
    return _bar_in(g, 2, lambda g, bar: g.model.geometry.slice(bar, axis="x", offset=2., dim=1))


def r14_solid(g):
    """a bar in a solid, sliced alone"""
    return _bar_in(g, 3, lambda g, bar: g.model.geometry.slice(bar, axis="x", offset=2., dim=1))


def r14_host(g):
    """a bar in a plate, the plate sliced"""
    return _bar_in(g, 2, lambda g, bar: g.model.geometry.slice(axis="x", offset=2.), 2)


def r14_fragment(g):
    """a bar in a plate, fragmented alone with a crossing line"""
    def cut(g, bar):
        geo = g.model.geometry
        x = geo.add_line(geo.add_point(2, 1, 0), geo.add_point(2, 1, 5))
        g.model.boolean.fragment([(1, t) for t in bar], [(1, x)], dim=1)
    return _bar_in(g, 2, cut)


def sizes_kept(g):
    """the mesh sizes that points were drawn with, after fragment_all (sum)"""
    import gmsh
    geo = g.model.geometry
    for x in (0, 1):
        p = [geo.add_point(*q, lc=.05) for q in ((x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0))]
        l = [geo.add_line(a, b) for a, b in zip(p, p[1:] + p[:1])]
        with g.parts.part(f"P{x}"):
            s = geo.add_plane_surface([geo.add_curve_loop(l)])
        g.labels.add(1, l, f"e{x}")
    g.parts.fragment_all()
    return sum(map(abs, gmsh.model.mesh.getSizes(_all(0)))), .3



def _tops_of(tags):
    import gmsh
    return sorted({int(f) for t in tags for f in gmsh.model.getAdjacencies(3, t)[1]})


def _curved(g, op, tool):
    """names on every side of a box and of a cone or a sphere, whose pole is a
    curve without length; right: no outer face of the result without a name"""
    import gmsh
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 1, 1, 1)
    b = geo.add_cone(.5, .5, .5, 0, 0, 1, .3, 0) if tool == "cone" else geo.add_sphere(1, 1, 1, .5)
    for n, t in (("a", a), ("b", b)):
        for d, k in closure([(3, t)]):
            if d < 3:
                g.labels.add(d, [k], f"{n}{d}_{k}")
    getattr(g.model.boolean, op)([a], [b])
    named = {e for n in g.labels.get_all(dim=2) for e in g.labels.entities(n, dim=2)}
    free = [t for _, t in _all(2) if t not in named]
    return len(free), 0


def curved_cut_cone(g):
    """box - cone, all sides named"""
    return _curved(g, "cut", "cone")


def curved_cut_sphere(g):
    """box - sphere, all sides named"""
    return _curved(g, "cut", "sphere")


def curved_fuse_sphere(g):
    """box + sphere, all sides named"""
    return _curved(g, "fuse", "sphere")


def r3_named(g):
    """a face that a cut deletes is reported by its name"""
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 1, 1, 1)
    b = geo.add_box(-1, -1, .5, 3, 3, 3)
    g.labels.add(2, _find(2, .5, .5, 1), "roof")
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        g.model.boolean.cut([a], [b])
    return any("roof" in str(w.message) for w in told), True


def r8_named(g):
    """a side that a fuse merged is reported by its name, and is in no group"""
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 1, 1, 1); b = geo.add_box(0, 0, 1, 1, 1, 1)
    g.labels.add(2, _find(2, .5, 0, .5), "front")
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        g.model.boolean.fuse([a], [b])
    return (any("front" in str(w.message) for w in told), _held_size(g, "front", 2)), (True, None)


def r8_part(g):
    """a load on a part that a fuse made one with another shape is refused"""
    geo = g.model.geometry
    geo.add_box(0, 0, 0, 1, 1, 1); geo.add_box(0, 0, 1, 1, 1, 1)
    # their sides are one: the part cannot say which half was its own
    g.parts.register("side", [(2, _find(2, .5, 0, .5)[0])])
    g.model.boolean.fuse([1], [2])
    g.mesh.sizing.set_global_size(.6); g.mesh.generation.generate(dim=3)
    try:
        g.loads.surface.traction(vector=(0, 0, -1.), target="side")
        g.mesh.queries.get_fem_data(dim=3)
        return "loaded", "refused"
    except ValueError:
        return "refused", "refused"


def r14_leftover(g):
    """a bar in a solid cut by a line, clean-up off: no old bar beside the pieces"""
    import gmsh
    geo = g.model.geometry
    geo.add_box(0, 0, 0, 4, 2, 1)
    bar = geo.add_line(geo.add_point(.3, 1, .5), geo.add_point(3.7, 1, .5))
    g.labels.add(1, [bar], "bar")
    g.parts.fragment_all()
    x = geo.add_line(geo.add_point(2, .7, .5), geo.add_point(2, 1.3, .5))
    g.model.boolean.fragment([(1, t) for t in g.labels.entities("bar", dim=1)], [(1, x)],
                             dim=1, cleanup_free=False)
    free = [t for _, t in _all(1) if not len(gmsh.model.getAdjacencies(1, t)[0])]
    return (_held_size(g, "bar", 1), round(sum(size((1, t)) for t in free), 6)), (3.4, 4.)


def r14_tool_across(g):
    """a plate in a solid, cut by a plate that is larger than the solid: names,
    volume, and all nodes of the plate in the mesh of the solid; or a refusal
    that names the solid and changes nothing"""
    import gmsh
    geo = g.model.geometry
    s = geo.add_box(0, 0, 0, 4, 4, 4); p = geo.add_rectangle(1, 1, 2, 2, 2)
    g.labels.add(3, [s], "S"); g.labels.add(2, [p], "P")
    g.model.boolean.fragment([(3, s)], [(2, p)], dim=3)
    t = gmsh.model.occ.addRectangle(-2, -2, 0, 9, 9)
    gmsh.model.occ.rotate([(2, t)], 0, 0, 0, 0, 1, 0, -math.pi / 2)
    gmsh.model.occ.translate([(2, t)], 2, 0, 0); gmsh.model.occ.synchronize()
    was = state(g)
    try:
        g.model.boolean.fragment("P", [(2, t)], dim=2, cleanup_free=False)
    except ValueError as x:
        return ("(3, " in str(x), state(g) == was), (True, True)
    g.mesh.sizing.set_global_size(1.); g.mesh.generation.generate(dim=3)
    solid = {int(n) for k in g.labels.entities("S", dim=3) for b in gmsh.model.mesh.getElements(3, k)[2] for n in b}
    own = {int(n) for k in g.labels.entities("P", dim=2) for n in gmsh.model.mesh.getNodes(2, k, True)[0]}
    return (_held_size(g, "S", 3), _held_size(g, "P", 2), len(own - solid)), (64., 4., 0)


def _partitioned(g, op, n):
    """the total on a group, a label and a part of the lower box, over the
    area: right 1 on any number of partitions"""
    geo = g.model.geometry
    got = {}
    for who, z in (("A", 0), ("B", 1)):
        with g.parts.part(who):
            got[who] = geo.add_box(0, 0, z, 1, 1, 1)
        f = _tops_of([got[who]])
        g.physical.add(2, f, name=f"g{who}"); g.labels.add(2, f, f"l{who}")
    op(got)
    g.mesh.sizing.set_global_size(.4); g.mesh.generation.generate(dim=3)
    if n:
        g.mesh.partitioning.partition(n)
    out = []
    for who in "AB":
        for target in ({"pg": f"g{who}"}, {"label": f"l{who}"}, {"target": who}):
            g.loads.load_defs.clear()
            g.loads.surface.traction(vector=(0, 0, -1.), **target)
            fem = g.mesh.queries.get_fem_data(dim=3)
            out.append(round(-sum((r.force_xyz or (0, 0, 0))[2] for r in fem.nodes.loads), 4))
    g.loads.load_defs.clear()
    return out, [6.] * 6


def _on_partitions(how, n):
    def check(g):
        return _partitioned(g, {
            "fragment_all": lambda got: g.parts.fragment_all(),
            "boolean.fragment": lambda got: g.model.boolean.fragment([got["A"]], [got["B"]]),
            "slice": lambda got: (g.parts.fragment_all(), g.model.geometry.slice(axis="x", offset=.4)),
        }[how], n)
    check.__name__ = f"r2_{how}_{n}"
    check.__doc__ = f"loads on two boxes after {how}, {n} partitions"
    return check


def _joint(g, then):
    """a group of all 11 faces of two joined boxes, then the lower one alone is changed"""
    geo = g.model.geometry
    a, b = geo.add_box(0, 0, 0, 1, 1, 1), geo.add_box(0, 0, 1, 1, 1, 1)
    g.parts.fragment_all()
    g.labels.add(2, [t for _, t in _all(2)], "all")
    then(a)
    return _held_size(g, "all", 2)


def r1_joint_sliced(g):
    """... sliced: the joint is two faces at one place, and is held once"""
    return _joint(g, lambda a: g.model.geometry.slice([a], axis="x", offset=.4)), 11.


def r1_joint_moved(g):
    """... moved: the joint is at two places, and is held at both"""
    return _joint(g, lambda a: g.model.transforms.translate([(3, a)], 5, 0, 0)), 12.


def r5_gravity(g):
    """gravity on a part of two solids that overlap by half (card)"""
    with g.parts.part("P"):
        g.model.geometry.add_box(0, 0, 0, 1, 1, 1); g.model.geometry.add_box(.5, .5, 0, 1, 1, 1)
    g.parts.fragment_all()
    g.mesh.sizing.set_global_size(.6); g.mesh.generation.generate(dim=3)
    g.loads.gravity(target="P", g=(0, 0, -1.), density=1.)
    fem = g.mesh.queries.get_fem_data(dim=3)
    return sum((r.force_xyz or (0, 0, 0))[2] for r in fem.nodes.loads), -1.75


def fuse_group_meshes(g):
    """the model can be meshed after fuse_group"""
    for n, z in (("p", 0), ("q", 1)):
        with g.parts.part(n):
            g.model.geometry.add_box(0, 0, z, 1, 1, 1)
    g.parts.fuse_group(["p", "q"], label="f")
    g.mesh.sizing.set_global_size(.6); g.mesh.generation.generate(dim=3)
    return sum(size((2, t)) for t in g.parts.get("f").entities[2]), 10.


def state(g):
    """All entities with their places, and all labels."""
    import gmsh
    return ([(e, *(round(c, 6) + 0. for c in gmsh.model.occ.getBoundingBox(*e))) for e in gmsh.model.occ.getEntities()],
            differ(), {(d, n): sorted(g.labels.entities(n, dim=d)) for d in range(4) for n in g.labels.get_all(dim=d)})


def _guest(kind, z=2):
    """A box 4 x 4 x 4 with a plate or a bar in it or on its top; joined."""
    def make_it(g):
        geo = g.model.geometry
        with g.parts.part("S"):
            s = geo.add_box(0, 0, 0, 4, 4, 4)
        with g.parts.part("P"):
            p = (2, geo.add_rectangle(1, 1, z, 2, 2)) if kind == "plate" else (
                1, geo.add_line(geo.add_point(1, 1, z), geo.add_point(3, 1, z)))
        g.labels.add(3, [s], "S"); g.labels.add(p[0], [p[1]], "P")
        g.labels.add(2, _tops_of([s]), "fS")
        g.parts.fragment_all()
        return p[0]
    return make_it


def _guest_now(g, d):
    """Size of the guest by label and by part, area of the sides of the box, whether
    its label names them, whether all nodes of the guest are in the mesh of the box,
    and whether the model lies twice or differs between Gmsh and OCC."""
    import gmsh
    P = [(d, t) for t in g.labels.entities("P", dim=d)]
    S = g.labels.entities("S", dim=3)
    fs = _tops_of(S)
    part = [(d, t) for t in g.parts.get("P").entities.get(d, [])]
    twice = len({(e[0], tuple(round(c, 5) for c in gmsh.model.occ.getCenterOfMass(*e)), round(size(e), 5)) for e in free_shapes() + _all(2)}) != len(set(free_shapes() + _all(2)))
    off = len(differ())
    g.mesh.sizing.set_global_size(.8); g.mesh.generation.generate(dim=3)
    solid = {int(n) for t in S for b in gmsh.model.mesh.getElements(3, t)[2] for n in b}
    own = {int(n) for e in P for n in gmsh.model.mesh.getNodes(*e, True)[0]}
    return (sum(map(size, P)), sum(map(size, part)), sum(size((2, t)) for t in fs),
            sorted(fs) == sorted(g.labels.entities("fS", dim=2)), len(own - solid), twice, off)


def _on(kind, z, how):
    """the guest alone is changed: is it still one guest, in or on the box?"""
    def check(g):
        geo = g.model.geometry
        d = _guest(kind, z)(g)
        P = [(d, t) for t in g.labels.entities("P", dim=d)]
        if how == "slice":
            geo.slice([t for _, t in P], axis="x", offset=2., dim=d)
        elif how == "fragment":     # with a smaller one that lies in the same place
            x = (1, geo.add_line(geo.add_point(2, .5, z), geo.add_point(2, 1.5, z)))
            g.model.boolean.fragment(P, [x], dim=d, cleanup_free=False)
        return _guest_now(g, d), (4. if d == 2 else 2.,) * 2 + (96., True, 0, False, 0)
    check.__name__ = f"r14_{kind}_{'in' if z == 2 else 'on'}_{how}"
    check.__doc__ = f"a {kind} {'in' if z == 2 else 'on the top of'} a solid, then {how} of the {kind} alone"
    return check


def r14_on_joint(g):
    """a bar on the joint of two solids, sliced alone: bar, in both solids, faces shared"""
    import gmsh
    geo = g.model.geometry
    a, b = geo.add_box(0, 0, 0, 4, 4, 4), geo.add_box(0, 0, 4, 4, 4, 4)
    bar = geo.add_line(geo.add_point(1, 1, 4), geo.add_point(3, 1, 4))
    for n, d, t in (("a", 3, a), ("b", 3, b), ("bar", 1, bar)):
        g.labels.add(d, [t], n)
    g.parts.fragment_all(); geo.slice("bar", axis="x", offset=2., dim=1)
    g.mesh.sizing.set_global_size(.8); g.mesh.generation.generate(dim=3)
    nodes = lambda n: {int(k) for t in g.labels.entities(n, dim=3) for b in gmsh.model.mesh.getElements(3, t)[2] for k in b}
    own = {int(n) for t in g.labels.entities("bar", dim=1) for n in gmsh.model.mesh.getNodes(1, t, True)[0]}
    fa, fb = (set(_tops_of(g.labels.entities(n, dim=3))) for n in "ab")
    return (_held_size(g, "bar", 1), len(own - nodes("a")), len(own - nodes("b")), len(fa & fb), len(differ())), (2., 0, 0, 1, 0)


def r14_wall_on_joint(g):
    """a wall that stands in one solid on the joint with another, sliced alone: the joint stays"""
    geo = g.model.geometry
    a, b = geo.add_box(0, 0, 0, 4, 4, 4), geo.add_box(0, 0, 4, 4, 4, 4)
    import gmsh
    w = gmsh.model.occ.addRectangle(1, 2, 4, 2, 2)
    gmsh.model.occ.rotate([(2, w)], 1, 2, 4, 1, 0, 0, math.pi / 2); gmsh.model.occ.synchronize()
    for n, d, t in (("a", 3, a), ("b", 3, b), ("w", 2, w)):
        g.labels.add(d, [t], n)
    for n, t in (("fa", a), ("fb", b)):
        g.labels.add(2, _tops_of([t]), n)
    g.parts.fragment_all(); geo.slice("w", axis="x", offset=2., dim=2)
    fa, fb = (set(_tops_of(g.labels.entities(n, dim=3))) for n in "ab")
    return (_held_size(g, "w", 2), sum(size((2, t)) for t in fa & fb), fa == set(g.labels.entities("fa", dim=2)),
            fb == set(g.labels.entities("fb", dim=2)), len(differ())), (4., 16., True, True, 0)


def r14_tool_on_neighbour(g):
    """a plate in a solid, cut by a plate that reaches the joint with another solid:
    refused with the solid named, nothing changed"""
    import gmsh
    geo = g.model.geometry
    a, b = geo.add_box(0, 0, 0, 4, 4, 4), geo.add_box(0, 0, 4, 4, 4, 4); p = geo.add_rectangle(1, 1, 2, 2, 2)
    g.labels.add(2, [p], "P"); g.labels.add(2, _tops_of([b]), "fb")
    g.parts.fragment_all()
    t = gmsh.model.occ.addRectangle(0, 0, 0, 3, 2)
    gmsh.model.occ.rotate([(2, t)], 0, 0, 0, 0, 1, 0, -math.pi / 2)
    gmsh.model.occ.translate([(2, t)], 2, 1, 1); gmsh.model.occ.synchronize()
    was = state(g)
    try:
        g.model.boolean.fragment("P", [(2, t)], dim=2, cleanup_free=False)
    except ValueError as x:
        return ("(3, " in str(x), state(g) == was), (True, True)
    return "done", "refused"


def _host(kind, z, op):
    """the box is changed with what lies in or on it"""
    def check(g):
        d = _guest(kind, z)(g)
        S = [(3, t) for t in g.labels.entities("S", dim=3)]
        tool = [(3, g.model.geometry.add_box(2, -1, -1, 9, 9, 9))]
        getattr(g.model.boolean, op)(S, tool)
        s = _guest_now(g, d)
        return (*s[:2], *s[4:]), ((2. if d == 2 else 1.,) * 2 + (0, False, 0))
    check.__name__ = f"r1_host_{op}_{kind}_{'in' if z == 2 else 'on'}"
    check.__doc__ = f"a solid with a {kind} {'in' if z == 2 else 'on'} it, {op}"
    return check


def _guest_bool(op, z):
    """the plate is changed with a boolean that does not name the solid: the load
    on it is its area, or the call refuses and changes nothing"""
    def check(g):
        import gmsh
        _guest("plate", z)(g)
        q = g.model.geometry.add_rectangle(2, .5, z, 5, 1.5)
        was = state(g)
        try:
            getattr(g.model.boolean, op)([(2, t) for t in g.labels.entities("P", dim=2)], [(2, q)], dim=2)
        except ValueError as x:
            return ("(3, " in str(x), state(g) == was), (True, True)
        want = _held_size(g, "P", 2)
        g.mesh.sizing.set_global_size(.8); g.mesh.generation.generate(dim=3)
        g.loads.surface.traction(vector=(0, 0, -1.), label="P")
        fem = g.mesh.queries.get_fem_data(dim=3)
        return -sum((r.force_xyz or (0, 0, 0))[2] for r in fem.nodes.loads), want
    check.__name__ = f"r8_{op}_of_a_plate_{'in' if z == 2 else 'on'}"
    check.__doc__ = f"{op} of a plate {'in' if z == 2 else 'on'} a solid that is not in the call: load = area, or refused"
    return check


def _guest_moved(z):
    def check(g):
        import gmsh
        _guest("plate", z)(g)
        g.model.transforms.translate("P", 0, 0, 9)
        at = lambda ts: [round(gmsh.model.occ.getCenterOfMass(2, t)[2], 6) for t in ts]
        fs = _tops_of(g.labels.entities("S", dim=3))
        return (at(g.labels.entities("P", dim=2)), at(g.parts.get("P").entities[2]),
                sum(size((2, t)) for t in g.labels.entities("fS", dim=2)), sorted(fs) == sorted(g.labels.entities("fS", dim=2)),
                len(differ())), ([z + 9.], [z + 9.], 96., True, 0)
    check.__name__ = f"r1_guest_moved_{'in' if z == 2 else 'on'}"
    check.__doc__ = f"a plate {'in' if z == 2 else 'on'} a solid is moved alone: its name goes with it, those of the solid stay"
    return check


def r1_moved_embedded(g):
    """a point that only the mesh embeds in a face, then the box is moved: every
    face label is at its place"""
    import gmsh
    geo = g.model.geometry
    b = geo.add_box(0, 0, 0, 1, 2, 3)
    at = lambda t: tuple(round(c, 5) for c in gmsh.model.occ.getCenterOfMass(2, t))
    was = {t: at(t) for _, t in _all(2)}
    for t in was:
        g.labels.add(2, [t], f"n{t}")
    p = geo.add_point(0, 1, 1)
    g.mesh.editing.embed([p], _find(2, 0, 1, 1.5), dim=0, in_dim=2)
    g.model.transforms.translate([(3, b)], 10, 0, 0)
    now = lambda t: [at(k) for k in (g.labels.entities(f"n{t}", dim=2) if f"n{t}" in g.labels.get_all(dim=2) else [])]
    return sum(now(t) != [(c[0] + 10, *c[1:])] for t, c in was.items()), 0


def _settings(op):
    """N is joined to A. The far face of N gets 12 points on each side, then A
    alone is changed, or nothing: triangles on that face"""
    def check(g):
        import gmsh
        geo = g.model.geometry
        for k, x in (("A", 0), ("N", 1)):
            g.labels.add(3, [geo.add_box(x, 0, 0, 1, 1, 1)], k)
        g.parts.fragment_all()
        a, = g.labels.entities("A", dim=3)
        far, = _find(2, 2, .5, .5)
        for _, c in gmsh.model.getBoundary([(2, far)], oriented=False):
            gmsh.model.mesh.setTransfiniteCurve(c, 12)
        gmsh.model.mesh.setTransfiniteSurface(far)
        {"fragment_all": lambda: g.parts.fragment_all(),
         "duplicates": lambda: g.model.queries.remove_duplicates(),
         "slice": lambda: geo.slice([a], axis="x", offset=.5, dim=3),
         "fragment": lambda: g.model.boolean.fragment([a], [geo.add_box(-.5, 0, 0, 1, 1, 1)]),
         "move": lambda: g.model.transforms.translate([(3, a)], -3, 0, 0),
         "cut": lambda: g.model.boolean.cut([a], [geo.add_box(-.5, -.5, .5, 1, 2, 2)])}[op]()
        g.mesh.sizing.set_global_size(.5)
        gmsh.model.mesh.generate(2)
        return len(gmsh.model.mesh.getElementsByType(2, _find(2, 2, .5, .5)[0])[0]), 242
    check.__name__ = f"settings_{op}"
    check.__doc__ = _settings.__doc__
    return check


def r1_host_before_bar(g):
    """a box and the bar that goes into its side are moved in one call, the box
    first: does the move work, and is the length under the bar's label 2 m"""
    import gmsh
    geo = g.model.geometry
    b = geo.add_box(1.5, 1, .5, 1, 1.5, 1)
    bar = geo.add_line(geo.add_point(0, 1.5, 1), geo.add_point(2, 1.5, 1))
    g.labels.add(3, [b], "box"); g.labels.add(1, [bar], "bar")
    g.model.boolean.fragment([(3, b)], [(1, bar)])
    g.model.transforms.translate(
        [(3, b), *((1, t) for t in g.labels.entities("bar", dim=1))], 0, 0, 50)
    bars = g.labels.entities("bar", dim=1)
    return (round(sum(size((1, t)) for t in bars), 6), min(
        gmsh.model.getBoundingBox(1, t)[2] for t in bars) > 40, differ()), (2, True, set())


def _neighbour(op):
    """A is joined to N; A alone is changed: the names of N hold its faces"""
    def check(g):
        geo = g.model.geometry
        with g.parts.part("A"):
            a = geo.add_box(0, 0, 0, 1, 1, 1)
        with g.parts.part("N"):
            n = geo.add_box(1, 0, 0, 1, 1, 1)
        for k, t in (("A", a), ("N", n)):
            g.labels.add(3, [t], k); g.labels.add(2, _tops_of([t]), f"f{k}")
        g.parts.fragment_all()
        q = geo.add_box(-1, 0, 0, 1, 1, 1) if op == "fuse" else geo.add_box(.5, -1, -1, 5, 5, 1.5)
        getattr(g.model.boolean, op)([(3, t) for t in g.labels.entities("A", dim=3)], [(3, q)])
        fa, fn = (set(_tops_of(g.labels.entities(k, dim=3))) for k in "AN")
        return (set(g.labels.entities("fN", dim=2)) == fn, set(g.parts.get("N").entities[2]) == fn,
                set(g.labels.entities("fA", dim=2)) <= fa, len(differ())), (True, True, True, 0)
    check.__name__ = f"r1_neighbour_{op}"
    check.__doc__ = f"{op} of one of two joined solids: the names of the other"
    return check


def r4_face_alone(g):
    """boolean.fragment of the top face of a box with a plate on it: the box has the pieces"""
    geo = g.model.geometry
    s = geo.add_box(0, 0, 0, 4, 4, 4); p = geo.add_rectangle(1, 1, 4, 2, 2)
    g.labels.add(2, _tops_of([s]), "fS"); g.labels.add(2, [p], "P")
    g.model.boolean.fragment([(2, _find(2, 2, 2, 4)[0] if len(_find(2, 2, 2, 4)) == 1 else
                                   [t for t in _find(2, 2, 2, 4) if t != p][0])], [(2, p)], dim=2)
    fs = _tops_of([t for _, t in _all(3)])
    return (sorted(fs) == sorted(g.labels.entities("fS", dim=2)), set(g.labels.entities("P", dim=2)) <= set(fs),
            sum(map(size, _all(2)))), (True, True, 96.)


RULES = {f.__name__: f for f in (
    *(_on(k, z, how) for k in ("bar", "plate") for z in (2, 4) for how in ("nothing", "slice", "fragment")),
    r14_on_joint, r14_wall_on_joint, r14_tool_on_neighbour, r4_face_alone, r1_moved_embedded, r1_host_before_bar,
    *map(_settings, ("fragment_all", "duplicates", "slice", "fragment", "move", "cut")),
    *(_host(k, z, op) for k in ("bar", "plate") for z in (2, 4) for op in ("cut", "intersect")),
    *(_guest_bool(op, z) for op in ("cut", "intersect", "fuse") for z in (2, 4)),
    *(_guest_moved(z) for z in (2, 4)), *(_neighbour(op) for op in ("cut", "intersect", "fuse")),
    curved_cut_cone, curved_cut_sphere, curved_fuse_sphere, r3_named, r8_named, r8_part,
    r14_leftover, r14_tool_across, r1_joint_sliced, r1_joint_moved, r5_gravity, fuse_group_meshes,
    *(_on_partitions(h, n) for h in ("fragment_all", "boolean.fragment", "slice") for n in (0, 1, 2, 6)),
    r5_coincident, r5_volume, r8_flush, r9_names, r11_face, r11_moved, r12_reused,
    r13_import, r14_slab, r14_solid, r14_host, r14_fragment, sizes_kept)}


def rule(name):
    import gmsh
    g = _session()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got, want = RULES[name](g)
        near = lambda a, b: (all(map(near, a, b)) and len(a) == len(b)) if isinstance(b, (tuple, list)) and isinstance(a, (tuple, list)) \
            else abs(a - b) < 1e-3 if isinstance(a, (int, float)) and isinstance(b, (int, float)) else a == b
        ok = near(got, want)
    except Exception as x:
        got, want, ok = f"RAISED {type(x).__name__}: {str(x)[:130]}", "?", False
    finally:
        try:
            gmsh.finalize()
        except Exception:
            pass
    return [f"{'  ' if ok else '**'} {name}: {" ".join(RULES[name].__doc__.split())} | got {got} | right {want}"]



# ---------------------------------------------------------------- random models
def _draw(r, dims):
    import gmsh
    occ = gmsh.model.occ
    q = lambda a, b: r.randint(a, b) / 2
    x, y, z = q(0, 4), q(0, 4), q(0, 3)
    k = r.choice({"solids": ["box"] * 4 + ["cylinder", "lying", "sphere", "cone", "torus", "pipe"],
                  "mixed": ["box", "box", "rectangle", "wall", "disk", "line", "line", "column"]}[dims])
    line = lambda *p: (1, occ.addLine(occ.addPoint(*p[:3]), occ.addPoint(*p[3:])))
    if k == "box":
        return 3, occ.addBox(x, y, z, q(1, 4), q(1, 4), q(1, 3))
    if k in ("rectangle", "wall"):
        t = occ.addRectangle(x, y, z, q(1, 4), q(1, 4))
        if k == "wall":
            occ.rotate([(2, t)], x, y, z, 1, 0, 0, math.pi / 2)
        return 2, t
    if k == "disk":
        return 2, occ.addDisk(x, y, z, .8, .6)
    if k == "line":
        return line(x, y, z, x + q(1, 4), y + q(0, 3), z)
    if k == "column":
        return line(x, y, z, x, y, z + q(1, 3))
    if k == "cylinder":
        return 3, occ.addCylinder(x, y, z, 0, 0, q(1, 4), q(1, 2))
    if k == "lying":
        return 3, occ.addCylinder(x, y, z, q(2, 4), 0, 0, q(1, 2) * .7)
    if k == "sphere":
        return 3, occ.addSphere(x, y, z, q(1, 3) * .9)
    if k == "cone":
        return 3, occ.addCone(x, y, z, 0, 0, q(2, 4), q(1, 2), r.choice([0, .3]))
    if k == "torus":
        return 3, occ.addTorus(x, y, z, 1.2, .35)
    h = q(2, 4)
    a, b = occ.addCylinder(x, y, z, 0, 0, h, .8), occ.addCylinder(x, y, z, 0, 0, h, .6)
    return occ.cut([(3, a)], [(3, b)])[0][0]


def _plain(seed):
    """How many entities plain Gmsh makes of the same shapes with one fragment."""
    import random
    import gmsh
    r = random.Random(seed)
    g = _session()
    kind = r.choice(("solids", "mixed"))
    try:
        for i in range(r.randint(2, 5)):
            _draw(r, kind); gmsh.model.occ.synchronize()
        gmsh.model.occ.fragment([e for e in _all(-1) if e[0] == 3 or not len(gmsh.model.getAdjacencies(*e)[0])], [])
        gmsh.model.occ.synchronize()
        return [len(_all(d)) for d in range(4)]
    finally:
        gmsh.finalize()


def random_model(seed):
    """Every face, edge and point has a label.  After each of three operations in a
    row the label has the size it had (after a cut, an intersect or a fuse: not
    more, and no outer face is without a label unless the fuse reported it).
    After the first fragment the model has as many entities as without names."""
    import random
    import gmsh
    plain = _plain(seed)
    r = random.Random(seed)
    g = _session()
    kind = r.choice(("solids", "mixed"))
    try:
        for i in range(r.randint(2, 5)):
            with g.parts.part(f"p{i}"):
                _draw(r, kind); gmsh.model.occ.synchronize()
        want = {}
        for e in gmsh.model.getEntities():
            g.labels.add(e[0], [e[1]], f"n{e[0]}_{e[1]}"); want[f"n{e[0]}_{e[1]}"] = e[0], size(e)
        cut = lambda how: getattr(g.model.boolean, how)(
            [t for t in g.parts.get("p0").entities[3]],
            [t for n, i in g.parts.instances.items() if n != "p0" for t in i.entities[3]])
        ops = {"slice": lambda: g.model.geometry.slice(axis="x", offset=1.3),
               "slice one": lambda: g.model.geometry.slice([t for _, t in _all(top)][:1], axis="y", offset=1.2, dim=top),
               "remove_duplicates": lambda: g.model.queries.remove_duplicates(),
               "make_conformal": lambda: g.model.queries.make_conformal(),
               "move all": lambda: g.model.transforms.translate(
                   [e for e in _all(-1) if e[0] == 3 or not len(gmsh.model.getAdjacencies(*e)[0])], 0, 0, 40)}
        top = max(d for d, _ in _all(-1))
        seq = [("fragment_all", g.parts.fragment_all)] + r.sample(sorted(ops.items()), 2)
        if kind == "solids" and seed % 3 == 0:
            how = r.choice(("cut", "fuse", "intersect")); seq = [(how, lambda: cut(how))]
        head = f"random {seed} ({kind}) " + ", ".join(n for n, _ in seq)
        for name, do in seq:
            with warnings.catch_warnings(record=True) as told:
                warnings.simplefilter("always"); do()
            live, occ = set(gmsh.model.getEntities()), set(gmsh.model.occ.getEntities())
            if live != occ:
                return [f"** {head} | {name}: in Gmsh or in OCC only {sorted(live ^ occ)[:5]}"]
            wrong, named = [], set()
            if name == "fragment_all" and (made := [len(_all(d)) for d in range(4)]) != plain:
                wrong.append(("points, curves, faces, solids", made, "without names", plain))
            for n, (d, s) in want.items():
                if d == 3 and name == "fuse":
                    continue        # it is the union now
                try:
                    es = [(d, t) for t in g.labels.entities(n, dim=d)]
                except KeyError:
                    es = []
                named.update(es)
                now = sum(size(e) for e in es) if set(es) <= live else math.nan
                more = name in ("cut", "fuse", "intersect")
                if not (now <= s * 1.0003 + 1e-9 if more else abs(now - s) <= 3e-4 * max(s, 1e-3)):
                    wrong.append((n, round(s, 5), round(now, 5)))
            if name in ("cut", "intersect") or name == "fuse" and not told:
                bare = [e for e in live if e[0] == 2 and e not in named and len(gmsh.model.getAdjacencies(*e)[0]) == 1]
                wrong += [("no label", e) for e in bare]
            if wrong:
                return [f"** {head} | {name}: {len(wrong)} wrong {wrong[:3]}"]
        return [f"   {head}"]
    except Exception as x:
        return [f"** random {seed} | RAISED {type(x).__name__}: {str(x)[:150]}"]
    finally:
        try:
            gmsh.finalize()
        except Exception:
            pass


# ---------------------------------------------------------------- joined first
def joined_model(seed, steps=None):
    """Boxes, plates and bars, a label on every side, joined; then three times one
    shape alone is changed.  After each: Gmsh and OCC agree; no label is dead;
    every piece that a label holds lies on the side it was put on; a label of a
    shape that was not changed keeps its size, one that was cut has what is left, and
    every other operation keeps all sizes.  A call that refuses changes nothing."""
    import random
    import gmsh
    r = random.Random(seed)
    g = _session(); geo = g.model.geometry
    q = lambda a, b: r.randint(a, b) / 2
    sides, trail = {}, []            # label -> (dim, box it is in, move)
    try:
        kinds = r.choice((["box", "box", "plate", "bar"], ["box"], ["plate", "plate", "bar"]))
        for i in range(r.randint(2, 4)):
            x, y, z = q(0, 4), q(0, 4), q(0, 3) if "box" in kinds else 0.
            k = r.choice(kinds) if i else kinds[0]
            with g.parts.part(f"p{i}"):
                if k == "box":
                    e = 3, geo.add_box(x, y, z, q(2, 4), q(2, 4), q(1, 3))
                elif k == "plate":
                    e = 2, geo.add_rectangle(x, y, z, q(1, 4), q(1, 4))
                else:
                    e = 1, geo.add_line(geo.add_point(x, y, z), geo.add_point(x + q(1, 4), y, z))
            for d, t in closure([e]):
                n = f"n{i}_{d}_{t}"
                g.labels.add(d, [t], n); sides[n] = d, gmsh.model.occ.getBoundingBox(d, t), size((d, t))
        first = r.choice(("fragment_all", "make_conformal", "boolean.fragment"))
        tops = [(d, t) for i in g.parts.instances.values() for d, t in [max((d, t) for d, ts in i.entities.items() for t in ts)]]
        {"fragment_all": g.parts.fragment_all, "make_conformal": g.model.queries.make_conformal,
         "boolean.fragment": lambda: g.model.boolean.fragment(tops[:1], tops[1:], dim=tops[0][0], cleanup_free=False)}[first]()
        trail.append(first)
        held_by = lambda: {n: [(d, t) for t in g.labels.entities(n, dim=d)] for d in range(4) for n in g.labels.get_all(dim=d)}
        in_box = lambda e, b: all(b[i] - 2e-3 <= c <= b[i + 3] + 2e-3 for x in [gmsh.model.occ.getBoundingBox(*e)] for j, c in enumerate(x) for i in [j % 3])
        def full(e, lying):
            """The guests too: what lies in e."""
            out, front = {e}, {e}
            while front:
                front = {(d - 1, int(b)) for d, t in front if d for b in gmsh.model.getAdjacencies(d, t)[1]} | {
                    (int(a), int(b)) for d, t in front if d > 1 for a, b in gmsh.model.mesh.getEmbedded(d, t)}
                front -= out; out |= front
            return out
        shorter = set()     # the sides that an earlier step cut
        for step in range(3):
            before = held_by()
            sizes = {n: sum(map(size, es)) for n, es in before.items()}
            pool = free_shapes() + [e for n, es in before.items() if es and es[0] in tops for e in es]
            if not pool:
                break       # an intersect left nothing
            pick = r.choice(sorted(set(pool)))
            d = pick[0]
            ops = ["slice", "fragment", "move all", "move", "conformal"] + ["cut", "intersect", "fuse"] * (d > 1)
            op = r.choice([o for o in ops if not steps or o in steps]); trail.append(f"{op} {pick}")
            o = [c + .27 for c in (q(0, 5), q(0, 5), q(0, 2) if "box" in kinds else -.27)]
            if op in ("slice", "move all", "move", "conformal"):
                tool = None
            else:
                tool = (3, geo.add_box(*o, 1.1, 1.3, .9)) if d == 3 else (2, geo.add_rectangle(o[0], o[1], gmsh.model.occ.getCenterOfMass(*pick)[2], 1.1, 1.3)) if d == 2 \
                    else (1, geo.add_line(geo.add_point(o[0], 0, gmsh.model.occ.getCenterOfMass(*pick)[2]), geo.add_point(o[0], 6, gmsh.model.occ.getCenterOfMass(*pick)[2])))
            made = []; ours = full(pick, True); was = state(g); up = 0
            was_live = set(gmsh.model.getEntities())
            # sides of pick that others have too: "at both places" (rule 1)
            shared = {e: size(e) for e in ours & set().union(*(full(x, True) for x in free_shapes() if x != pick and pick not in full(x, True)), set())}
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if op == "slice":
                        geo.slice([pick[1]], axis="x", offset=o[0], dim=d)
                    elif op == "conformal":
                        g.model.queries.make_conformal()
                    elif op == "move all":
                        up = 50; every = sorted(free_shapes(), reverse=True)
                        g.model.transforms.translate(every, 0, 0, 50)
                    elif op == "move":
                        up = 50; g.model.transforms.translate([pick], 0, 0, 50)
                    elif op == "fragment":
                        g.model.boolean.fragment([pick], [tool], dim=d, cleanup_free=False)
                    else:
                        made = getattr(g.model.boolean, op)([pick], [tool], dim=d)
            except ValueError as x:
                if "lies in or on" not in str(x):
                    raise
                trail[-1] += " refused"
                if state(g) != was:
                    return [f"** joined {seed} {trail}: the refusal changed the model"]
                g.model.queries.remove([tool], recursive=True)
                continue
            now, live = held_by(), set(gmsh.model.getEntities())
            bad = [("differ", sorted(differ())[:4])] if differ() else []
            for n, (k, box, _) in sides.items():
                es, had = now.get(n, []), before.get(n, [])
                if set(es) - live or len(set(es)) < len(es):
                    bad.append((n, "dead or twice")); continue
                s, s0 = sum(map(size, es)), sizes.get(n, 0.)
                places = [box] + ([(*box[:2], box[2] + 50, *box[3:5], box[5] + 50)] if up else [])
                if op == "move all":
                    places = places[1:]
                shrunk = op in ("cut", "intersect", "fuse") and set(had) & ours
                if not all(any(in_box(e, b) for b in places) for e in es) and not (op == "fuse" and k == d):
                    bad.append((n, "at another place", es[:3]))
                elif shrunk and s > s0 * 1.001 + 1e-9 and not (op == "fuse" and k == d) or not shrunk and not (
                        s0 * .999 - 1e-9 <= s <= (s0 + (sum(shared.get(e, 0.) for e in set(had)) if op == "move" else 0)) * 1.001 + 1e-9):
                    bad.append((n, "size", round(s0, 4), round(s, 4)))
                elif op == "move" and had and set(had) <= {pick} and not all(in_box(e, places[1]) for e in es):
                    bad.append((n, "the name of the moved shape stayed"))
            # what the cut left of a side has its name (the tool is off the grid)
            left = set().union(*(full((d, t), True) for t in made), set()) if op in ("cut", "intersect") else ()
            for n, (k, box, _) in sides.items():
                if set(before.get(n, ())) & ours and n not in shorter:
                    has = [gmsh.model.occ.getBoundingBox(*e) for e in now.get(n, ())]
                    # a joint stays with the shape that was not changed
                    miss = [e for e in left if e[0] == k and in_box(e, box) and not any(in_box(e, h) for h in has)]
                    if miss:
                        bad.append((n, "does not hold", miss[:3]))
            if left:
                shorter |= {n for n, es in before.items() if set(es) & ours}
            for n, inst in g.parts.instances.items():
                pe = {(k, t) for k, ts in inst.entities.items() for t in ts}
                if pe - live:
                    bad.append((f"part {n}", "dead", sorted(pe - live)[:3]))
            seen = {}
            for e in (free_shapes() + _all(2)) if op not in ("move",) else ():
                at = e[0], tuple(round(c, 4) for c in gmsh.model.occ.getBoundingBox(*e)), round(size(e), 4)
                if seen.setdefault(at, e) != e and e in live - was_live and e[0] == d and op in ("slice", "fragment"):
                    bad.append(("twice in the model", seen[at], e))
            if bad:
                return [f"** joined {seed} {trail}: {len(bad)} wrong {bad[:3]}"]
            if op == "move":        # the regions are at two places now
                break
            if op == "move all":
                sides = {n: (k, (*b[:2], b[2] + 50, *b[3:5], b[5] + 50), z) for n, (k, b, z) in sides.items()}
                break
            if op == "fuse":
                break
        return [f"   joined {seed} {trail}"]
    except Exception as x:
        return [f"** joined {seed} {trail} | RAISED {type(x).__name__}: {str(x)[:150]} {traceback.format_exc()[-260:] if not isinstance(x, ValueError) else ''}".replace(chr(10), " / ")]
    finally:
        try:
            gmsh.finalize()
        except Exception:
            pass


# ---------------------------------------------------------------- nothing named
def bare(model):
    """The entities after every operation on a model without parts, groups and
    labels.  The operations of g.parts and those that need a name are left out."""
    import gmsh
    out = []
    def join(g, a, b):
        g.model.queries.make_conformal()

    def last(d):            # the newest shape of that dimension: a piece of B
        return [(d, max(t for _, t in _all(d)))]
    more = {
        "joined, slice one": lambda g, a, b: (join(g, a, b), g.model.geometry.slice(
            [t for _, t in last(b[0])], axis="x", offset=1.3, dim=b[0])),
        "joined, move one": lambda g, a, b: (join(g, a, b), g.model.transforms.translate(last(b[0]), 0, 0, 9)),
        "joined, cut one": lambda g, a, b: (join(g, a, b), b[0] > 1 and g.model.boolean.cut(
            last(b[0]), [g.model.geometry.add_box(1.1, -9, -9, 20, 20, 20) and (3, max(t for _, t in _all(3)))]
            if b[0] == 3 else [(2, g.model.geometry.add_rectangle(1.1, -9, 0, 20, 20))], dim=b[0])),
        "joined, fragment one": lambda g, a, b: (join(g, a, b), b[0] == 1 and g.model.boolean.fragment(
            last(1), [(1, g.model.geometry.add_line(g.model.geometry.add_point(2, -5, 0), g.model.geometry.add_point(2, 9, 0)))], dim=1)),
    }
    for op, do in {**OPS, **more}.items():
        if "parts." in op or "edit" in op or op == "fuse_group" or op.startswith("fragment"):
            continue
        A, B = MODELS[model]
        if op in SOLIDS_ONLY and A.dim < 3 or op in SAME_DIM and A.dim != B.dim:
            continue
        g = _session()
        try:
            a, b = make(g, A), make(g, B)
            try:
                do(g, a, b)
                gmsh.model.occ.synchronize()
                said = [(d, t, *(round(c, 5) + 0. for c in gmsh.model.occ.getBoundingBox(d, t))) for d, t in gmsh.model.occ.getEntities()]
            except Exception as x:
                said = f"RAISED {type(x).__name__}"
            out.append(f"{model} | {op} | {said}")
        finally:
            gmsh.finalize()
    return out


def main():
    import apeGmsh
    print(apeGmsh.__file__)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out"); ap.add_argument("--only", default=""); ap.add_argument("--no-load", action="store_true")
    ap.add_argument("--child"); ap.add_argument("--random", type=int, default=0); ap.add_argument("--joined", type=int, default=0); ap.add_argument("--steps", nargs="*", help="with --joined: these operations only"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bare", action="store_true", help="with --out: nothing named")
    a = ap.parse_args()
    if a.child:
        model, sep, op = a.child.partition("::")
        if model in ("random", "joined", "bare"):
            with open(a.out, "a", encoding="utf8") as f:
                for x in range(int(op), int(op) + 10) if model != "bare" else [op]:
                    f.write("\n".join({"random": random_model, "joined": lambda x: joined_model(x, a.steps), "bare": bare}[model](x)) + "\n"); f.flush()
            os._exit(0)
        with open(a.out, "a", encoding="utf8") as f:
            for o in ([op] if op else OPS if model in MODELS else [None]):
                if a.only and a.only not in f"{model} | {o}" and a.only not in model:
                    continue
                f.write(f"<{model}::{o}>\n"); f.flush()
                f.write("\n".join(case(model, o, not a.no_load) if o else rule(model)) + "\n"); f.flush()
        return
    out = a.out or "oracle.txt"
    jobs = [n for n in [*MODELS, *RULES] if not a.only or a.only in n or n in MODELS]
    if a.random:
        jobs = [f"random::{s}" for s in range(a.seed, a.seed + a.random, 10)]
    if a.joined:
        jobs = [f"joined::{s}" for s in range(a.seed, a.seed + a.joined, 10)]
    if a.bare:
        jobs = [f"bare::{m}" for m in MODELS]
    t0, running, texts = time.time(), [], {}
    todo = list(enumerate(jobs))
    while todo or running:
        while todo and len(running) < 3:
            i, n = todo.pop(0)
            part = f"{out}.{i}"
            open(part, "w").close()
            cmd = [sys.executable, __file__, "--child", n, "--out", part, "--only", a.only] + ["--no-load"] * a.no_load + (["--steps", *a.steps] if a.steps else [])
            running.append((i, part, n, time.time(), subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(part + ".err", "w"))))
        time.sleep(.1)
        for r in list(running):
            i, part, n, t, p = r
            if p.poll() is None and time.time() - t < 240:
                continue
            late = p.poll() is None
            if late:
                p.kill()
            p.wait(); err = open(part + ".err", errors="replace").read()
            text = open(part, encoding="utf8").read(); os.remove(part)
            try:
                os.remove(part + ".err")
            except OSError:
                pass
            if late or p.returncode:
                text += f"** {n}: {'TIME LIMIT' if late else f'EXIT {p.returncode}'} {err[-300:]}\n"
            texts[i] = text; running.remove(r)
    lines = [l for i in sorted(texts) for l in texts[i].splitlines() if l and not (l.startswith("<") and l.endswith(">"))]
    wrong = sum(l.startswith("**") for l in lines)
    lines.append(f"{len(lines)} lines, {wrong} wrong, {time.time() - t0:.0f} s")
    open(out, "w", encoding="utf8").write("\n".join(lines) + "\n")
    print(lines[-1])


if __name__ == "__main__":
    main()
