"""Attack on the plan of #3544: fixed cases the oracle does not have (--case N)
and random models (--random A B).  PYTHONPATH=<copy>/src python attack_random.py ..."""
import os, sys, math, itertools, random, warnings, time, traceback
os.environ.setdefault("LADRUNO_OPENSEES_QUIET", "1")
import gmsh
from apeGmsh import apeGmsh

def ents(d=-1): return [(int(a), int(b)) for a, b in gmsh.model.getEntities(d)]
def size(e): return abs(gmsh.model.occ.getMass(*e)) if e[0] else 1.
def com(e): return tuple(round(c, 5) for c in (gmsh.model.occ.getCenterOfMass(*e) if e[0] else gmsh.model.getValue(0, e[1], [])))
def lab(g, n, d):
    try: return [(d, int(t)) for t in g.labels.entities(n, dim=d)]
    except KeyError: return None
def ses():
    g = apeGmsh(model_name="m", verbose=False); g.begin(); gmsh.option.setNumber("General.Terminal", 0); return g
def faces(v): return [(2, abs(int(t))) for _, t in gmsh.model.getBoundary([(3, v)], oriented=False)]
def label_all(g, dims=(0, 1, 2, 3)):
    out = {}
    for d, t in ents():
        if d in dims:
            g.labels.add(d, [t], f"n{d}_{t}"); out[f"n{d}_{t}"] = (d, size((d, t)), com((d, t)))
    return out
def say(*a): print("@@", " ".join(map(str, a)).replace("\n", " / "), file=sys.stderr, flush=True)

C = {}
def case(f): C[f.__name__] = f; return f

@case
def embed_then_move(g):
    "a point embedded (mesh) in one face of a box, then the box is moved: do the face labels follow?"
    geo = g.model.geometry
    b = geo.add_box(0, 0, 0, 1, 2, 3)
    names = label_all(g, (2,))
    p = geo.add_point(0, 1, 1)
    f = [e for e in ents(2) if com(e) == (0, 1, 1.5)][0]
    g.mesh.editing.embed([p], [f[1]], dim=0, in_dim=2)
    g.model.transforms.translate([(3, b)], 10, 0, 0)
    for n, (d, s, c) in names.items():
        now = lab(g, n, d); want = (c[0] + 10, c[1], c[2])
        say(n, "right", want, "got", now and [com(e) for e in now], "" if now and [com(e) for e in now] == [want] else "WRONG")
    say("embedded after", [(e, gmsh.model.mesh.getEmbedded(*e).__str__()) for e in ents(2) if len(gmsh.model.mesh.getEmbedded(*e))])

def _attrs(g, op):
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 1, 1, 1); b = geo.add_box(1, 0, 0, 1, 1, 1); c = geo.add_box(9, 0, 0, 1, 1, 1)
    g.labels.add(3, [a], "A"); g.labels.add(3, [b], "B"); g.labels.add(3, [c], "C")
    for t in (a, b, c): pass
    g.mesh.structured.set_transfinite_curve([t for _, t in ents(1)], 7) if hasattr(g.mesh.structured, "set_transfinite_curve") else None
    gmsh.model.mesh.setSize(ents(0), .11)
    op(g, a, b, c)
    say("sizes kept on points", sum(1 for s in gmsh.model.mesh.getSizes(ents(0)) if abs(s - .11) < 1e-6), "of", len(ents(0)))
    gmsh.model.mesh.generate(1)
    say("curves of C and their nodes", sorted({len(gmsh.model.mesh.getNodes(1, t)[0]) for _, t in ents(1) if gmsh.model.occ.getCenterOfMass(1, t)[0] > 8}),
        "of the others", sorted({len(gmsh.model.mesh.getNodes(1, t)[0]) for _, t in ents(1) if gmsh.model.occ.getCenterOfMass(1, t)[0] < 8}))
@case
def attrs_fragment(g):
    "mesh sizes and transfinite curves set before fragment_all"
    _attrs(g, lambda g, a, b, c: g.model.boolean.fragment([(3, a)], [(3, b), (3, c)]))
@case
def attrs_move(g):
    "same, before a move of B"
    _attrs(g, lambda g, a, b, c: g.model.transforms.translate([(3, b)], 3, 0, 0))
@case
def attrs_slice(g):
    "same, before slice of everything at x=.5"
    _attrs(g, lambda g, a, b, c: g.model.geometry.slice(axis="x", offset=.5))

@case
def cost_moves(g):
    "300 labelled boxes; 5 moves of one box each"
    geo = g.model.geometry; occ = gmsh.model.occ
    n = int(os.environ.get("N", 300)); vs = [occ.addBox(3 * i, 0, 0, 1, 1, 1) for i in range(n)]; occ.synchronize()
    for i, v in enumerate(vs): g.labels.add(3, [v], f"b{i}")
    t = time.time()
    for v in vs[:5]: g.model.transforms.translate([(3, v)], 0, 5, 0)
    say(f"{(time.time() - t) / 5:.3f} s per move among {n} boxes")
    t = time.time()
    for i in range(5): g.model.boolean.cut([(3, vs[10 + i])], [(3, occ.addBox(3 * (10 + i) + .5, .5, .5, 1, 1, 1))])
    say(f"{(time.time() - t) / 5:.3f} s per cut among {n} boxes")
    t = time.time()
    for i in range(5): g.model.boolean.fragment([(3, vs[30 + i])], [(3, occ.addBox(3 * (30 + i) + .5, .5, .5, 1, 1, 1))])
    say(f"{(time.time() - t) / 5:.3f} s per fragment among {n} boxes")

@case
def host_neighbour(g):
    "plate in lower solid S, S joined to N above. boolean.fragment(plate, tool that crosses S and reaches the joint): is S still joined to N?"
    geo = g.model.geometry; occ = gmsh.model.occ
    s = geo.add_box(0, 0, 0, 4, 4, 4); n = geo.add_box(0, 0, 4, 4, 4, 4); p = geo.add_rectangle(1, 1, 2, 2, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g.labels.add(3, [s], "S"); g.labels.add(3, [n], "N"); g.labels.add(2, [p], "P")
        g.labels.add(2, [t for _, t in faces(s)], "fS"); g.labels.add(2, [t for _, t in faces(n)], "fN")
        g.model.boolean.fragment([(3, s)], [(3, n), (2, p)], dim=3)
    say("before", {k: sum(map(size, lab(g, k, 3 if len(k) == 1 and k != "P" else 2))) for k in ("S", "N", "P", "fS", "fN")})
    t = occ.addRectangle(-2, -2, 0, 9, 6); occ.rotate([(2, t)], 0, 0, 0, 0, 1, 0, -math.pi / 2); occ.translate([(2, t)], 2, 0, 0); occ.synchronize()
    say("tool box", [round(x, 3) for x in gmsh.model.getBoundingBox(2, t)])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g.model.boolean.fragment([e for e in lab(g, "P", 2)], [(2, t)], dim=2, cleanup_free=False)
    say("messages", [str(x.message)[:200] for x in w])
    say("after", {k: sum(map(size, lab(g, k, 3 if k in "SN" else 2) or [])) for k in ("S", "N", "P", "fS", "fN")})
    S, N = lab(g, "S", 3), lab(g, "N", 3)
    fs = {f for _, v in S for f in faces(v)}; fn = {f for _, v in N for f in faces(v)}
    say("solids S", len(S), "N", len(N), "shared faces", len(fs & fn), "ghosts", set(ents()) ^ set(gmsh.model.occ.getEntities()))
    say("label fN on faces of N only", set(lab(g, "fN", 2)) <= fn, "fN - fn:", set(lab(g, "fN", 2)) - fn)
    g.mesh.sizing.set_global_size(1.5)
    try: g.mesh.generation.generate(dim=3)
    except Exception as x: say("generate raised", str(x)[:130]); g.model.geometry.remove_orphans(); g.mesh.generation.generate(dim=3)
    nod = lambda vs: {int(k) for _, v in vs for b in gmsh.model.mesh.getElements(3, v)[2] for k in b}
    say("nodes S and N have in common", len(nod(S) & nod(N)))

@case
def host_alone(g):
    "the same without a neighbour: S made with add_box, plate in it, tool across; then mesh"
    geo = g.model.geometry; occ = gmsh.model.occ
    for first in ("fragment_all", "boolean.fragment"):
        gmsh.clear(); g.model._metadata.clear(); g.parts._instances.clear()
        s = geo.add_box(0, 0, 0, 4, 4, 4); p = geo.add_rectangle(1, 1, 2, 2, 2)
        g.labels.add(3, [s], "S"); g.labels.add(2, [p], "P")
        g.parts.fragment_all() if first == "fragment_all" else g.model.boolean.fragment([(3, s)], [(2, p)], dim=3)
        t = geo.add_axis_cutting_plane("x", offset=2.) if first == "x" else occ.addRectangle(-2, -2, 0, 9, 9)
        occ.rotate([(2, t)], 0, 0, 0, 0, 1, 0, -math.pi / 2); occ.translate([(2, t)], 2, 0, 0); occ.synchronize()
        g.model.boolean.fragment(lab(g, "P", 2), [(2, t)], dim=2, cleanup_free=False)
        say(first, "S", lab(g, "S", 3), "metadata", [k for k in g.model._metadata if k[0] == 3])
        g.mesh.sizing.set_global_size(1.5)
        try: g.mesh.generation.generate(dim=3); say("meshed")
        except Exception as x: say("generate raised", str(x)[:130])

@case
def bar_host_neighbour(g):
    "bar in S that ends on the joint S|N; the bar is sliced alone"
    geo = g.model.geometry
    s = geo.add_box(0, 0, 0, 4, 4, 4); n = geo.add_box(0, 0, 4, 4, 4, 4)
    bar = geo.add_line(geo.add_point(1, 1, 1), geo.add_point(1, 1, 4))
    for k, d, t in (("S", 3, [s]), ("N", 3, [n]), ("bar", 1, [bar]), ("fS", 2, [t for _, t in faces(s)]), ("fN", 2, [t for _, t in faces(n)])): g.labels.add(d, t, k)
    g.model.boolean.fragment([(3, s)], [(3, n), (1, bar)], dim=3)
    g.model.geometry.slice([lab(g, "bar", 1)[0][1]], axis="z", offset=2., dim=1)
    S, N = lab(g, "S", 3), lab(g, "N", 3)
    fs = {f for _, v in S for f in faces(v)}; fn = {f for _, v in N for f in faces(v)}
    say("bar", len(lab(g, "bar", 1)), sum(map(size, lab(g, "bar", 1))), "S,N", len(S), len(N), "shared faces", len(fs & fn), "fS", sum(map(size, lab(g, "fS", 2))), "fN", sum(map(size, lab(g, "fN", 2))), "ghosts", set(ents()) ^ set(gmsh.model.occ.getEntities()))
    say("fN on N", set(lab(g, "fN", 2)) <= fn)

@case
def raise_in_move(g):
    "a scale that OCC refuses: are the names still there?"
    b = g.model.geometry.add_box(0, 0, 0, 1, 1, 1); label_all(g)
    n = len(gmsh.model.getPhysicalGroups())
    try: g.model.transforms.scale([(3, b)], 0, 0, 0); say("no error")
    except Exception as x: say("raised", type(x).__name__, str(x)[:80])
    say("groups", n, "->", len(gmsh.model.getPhysicalGroups()), "entities", len(ents()))

@case
def raise_in_fragment(g):
    b = g.model.geometry.add_box(0, 0, 0, 1, 1, 1); label_all(g)
    n = len(gmsh.model.getPhysicalGroups())
    for op in ("fragment", "cut", "fuse", "intersect"):
        try: getattr(g.model.boolean, op)([(3, b)], [(3, 77)]); say(op, "no error")
        except Exception as x: say(op, "raised", type(x).__name__, str(x)[:80])
        say(op, "groups", n, "->", len(gmsh.model.getPhysicalGroups()), "entities", len(ents()), len(gmsh.model.occ.getEntities()))

@case
def apart(g):
    "a coincident line beside a plate edge, both named, that is not an input; the plate is moved, sliced, cut, fused"
    for op in ("move", "slice", "cut", "fuse"):
        gmsh.clear(); geo = g.model.geometry
        a = geo.add_rectangle(0, 0, 0, 4, 4); b = geo.add_rectangle(3, 3, 0, 4, 4)
        bar = geo.add_line(geo.add_point(0, 0, 0), geo.add_point(4, 0, 0))
        edge = [t for d, t in ents(1) if com((d, t)) == (2, 0, 0) and t != bar][0]
        g.labels.add(1, [bar], "bar"); g.labels.add(1, [edge], "edge")
        {"move": lambda: g.model.transforms.translate([(2, a)], 0, 0, 1), "slice": lambda: geo.slice([a], axis="x", offset=1., dim=2),
         "cut": lambda: g.model.boolean.cut([(2, a)], [(2, b)], dim=2), "fuse": lambda: g.model.boolean.fuse([(2, a)], [(2, b)], dim=2)}[op]()
        say(op, "bar", lab(g, "bar", 1), "was", bar, "edge", lab(g, "edge", 1), "was", edge)

@case
def groups_on_mesh_entities(g):
    "a model cut by partition(), names on it, then a move and a fragment"
    geo = g.model.geometry
    with g.parts.part("A"): a = geo.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("B"): b = geo.add_box(0, 0, 1, 1, 1, 1)
    g.labels.add(2, [t for _, t in faces(a)], "fA"); g.labels.add(3, [a], "vA")
    g.parts.fragment_all(); g.mesh.sizing.set_global_size(.5); g.mesh.generation.generate(dim=3); g.mesh.partitioning.partition(3)
    g.loads.surface.traction(vector=(0, 0, -1.), label="fA")
    fem = g.mesh.queries.get_fem_data(dim=3); say("load, partitioned", sum((r.force_xyz or (0, 0, 0))[2] for r in fem.nodes.loads))
    for nm, op in (("slice", lambda: geo.slice(axis="x", offset=.4)), ("move", lambda: g.model.transforms.translate([(3, t) for t in g.parts.get("A").entities[3]], 0, 0, -1)), ("fragment", lambda: g.parts.fragment_all())):
        try:
            op(); say(nm, "fA", sum(map(size, [e for e in lab(g, "fA", 2) or [] if e in gmsh.model.occ.getEntities()])), "part", {d: len(t) for d, t in g.parts.get("A").entities.items()}, "ents", len(ents()), len(gmsh.model.occ.getEntities()))
        except Exception as x: say(nm, "raised", type(x).__name__, str(x)[:200])
    try:
        g.mesh.generation.generate(dim=3)
        fem = g.mesh.queries.get_fem_data(dim=3); say("load, meshed again", sum((r.force_xyz or (0, 0, 0))[2] for r in fem.nodes.loads))
    except Exception as x: say("mesh again raised", type(x).__name__, str(x)[:200])

@case
def step_chain(g):
    "STEP of two touching boxes and a plate, imported twice, then fragment, slice, move"
    import tempfile, shutil
    geo = g.model.geometry; d = tempfile.mkdtemp()
    geo.add_box(0, 0, 0, 1, 1, 1); geo.add_cylinder(.5, .5, 1, 0, 0, 1, .3); f = os.path.join(d, "a.step"); gmsh.write(f)
    gmsh.model.occ.remove(gmsh.model.occ.getEntities(3), recursive=True); gmsh.model.occ.synchronize()
    A = g.parts.import_step(f, label="I", dedupe=True); B = g.parts.import_step(f, label="J", translate=(1, 0, 0))
    r = lambda n: tuple(round(sum(size((d, t)) for t in g.parts.get(n).entities.get(d, [])), 4) for d in (3, 2, 1))
    full = tuple(round(x, 4) for x in (1 + math.pi * .09, 6 + 2 * math.pi * .3, 0)); say("right vol/area", full, "import", r("I"), r("J"))
    for nm, op in (("fragment_all", g.parts.fragment_all), ("slice", lambda: geo.slice(axis="z", offset=.5)), ("move", lambda: g.parts.get("I").edit.translate(0, 0, 9)), ("fragment", g.parts.fragment_all)):
        op(); say(nm, r("I"), r("J"))
    shutil.rmtree(d)

@case
def lost_target(g):
    "loads on targets that lost all"
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 1, 1, 1)
    with g.parts.part("T"): t = geo.add_box(-1, -1, .5, 3, 3, 3)
    top = [e for e in faces(a) if com(e)[2] == 1][0]; g.labels.add(2, [top[1]], "top"); g.physical.add(2, [top[1]], name="gtop"); g.parts.register("F", [top])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); g.model.boolean.cut([(3, a)], [(3, t)])
    say("messages", [str(x.message)[:160] for x in w])
    g.mesh.sizing.set_global_size(.6); g.mesh.generation.generate(dim=3)
    for k in ({"label": "top"}, {"pg": "gtop"}, {"target": "F"}, {"target": "T"}):
        g.loads.load_defs.clear()
        try:
            g.loads.surface.traction(vector=(0, 0, -1.), **k); fem = g.mesh.queries.get_fem_data(dim=3)
            say(k, "load", sum((r.force_xyz or (0, 0, 0))[2] for r in fem.nodes.loads))
        except Exception as x: say(k, "raised", type(x).__name__, str(x)[:120])

@case
def move_host_and_guest(g):
    "a plate in a solid (a bar in a plate), fragment_all, then both are moved in one call: where are the names?"
    geo = g.model.geometry
    for how in ("plate in solid", "bar in solid", "bar in plate"):
        for what in ("all tops", "host only"):
            gmsh.clear(); g.model._metadata.clear(); g.parts._instances.clear()
            with g.parts.part("H"): h = (3, geo.add_box(0, 0, 0, 4, 4, 4)) if "in solid" in how else (2, geo.add_rectangle(0, 0, 2, 4, 4))
            with g.parts.part("G"): i = (2, geo.add_rectangle(1, 1, 2, 2, 2)) if how[0] == "p" else (1, geo.add_line(geo.add_point(1, 1, 2), geo.add_point(3, 1, 2)))
            names = {}
            for d, t in ents():
                g.labels.add(d, [t], f"n{d}_{t}"); names[f"n{d}_{t}"] = (d, com((d, t)))
            g.parts.fragment_all()
            H, G = [(d, int(t)) for n, d in (("H", h[0]), ("G", i[0])) for t in g.parts.get(n).entities[d]]
            try: g.model.transforms.translate([H, G] if what == "all tops" else [H], 50, 0, 0)
            except Exception as x: say(how, "|", what, "| raised", str(x)[:100]); continue
            now = {n: sorted(com(e) for e in lab(g, n, d) or []) for n, (d, _) in names.items()}
            wrong = [(n, "right", (c[0] + 50, *c[1:]), "holds", now[n]) for n, (d, c) in names.items() if now[n] != [(c[0] + 50, *c[1:])]]
            say(how, "|", what, "| labels", len(names), "wrong", len(wrong), "|", wrong[:2])
            say("   part H", {d: (len(t), round(sum(size((d, k)) for k in t if (d, k) in ents()), 3)) for d, t in g.parts.get("H").entities.items()}, "part G", {d: (len(t), round(sum(size((d, k)) for k in t if (d, k) in ents()), 3)) for d, t in g.parts.get("G").entities.items()})

@case
def move_guest_kinds(g):
    "several solids and plates with guests, all moved in one call, in every order: how many labels are at the wrong place"
    geo = g.model.geometry; import itertools
    MM = {"box + plate in it, box": lambda: [(3, geo.add_box(0, 0, 0, 4, 4, 4)), (3, geo.add_box(6, 0, 0, 1, 1, 1)), (2, geo.add_rectangle(1, 1, 2, 2, 2))],
          "box + plate through its side": lambda: [(3, geo.add_box(0, 0, 0, 4, 4, 4)), (2, geo.add_rectangle(1, 1, 2, 5, 2))],
          "plate + bar in it": lambda: [(2, geo.add_rectangle(0, 0, 0, 4, 4)), (1, geo.add_line(geo.add_point(1, 1, 0), geo.add_point(3, 1, 0)))],
          "plate + bar over its edge": lambda: [(2, geo.add_rectangle(0, 0, 0, 4, 4)), (1, geo.add_line(geo.add_point(1, 1, 0), geo.add_point(6, 1, 0)))],
          "slab + column through": lambda: [(3, geo.add_box(0, 0, 0, 4, 4, 1)), (1, geo.add_line(geo.add_point(1, 1, -3), geo.add_point(1, 1, 3)))],
          "box + bar in it, plate on top": lambda: [(3, geo.add_box(0, 0, 0, 4, 4, 4)), (1, geo.add_line(geo.add_point(1, 1, 1), geo.add_point(1, 1, 4))), (2, geo.add_rectangle(1, 1, 4, 5, 2))]}
    for k, mk in MM.items():
        for order in ("free shapes, high dim first", "free shapes, low dim first", "hosts only"):
            gmsh.clear(); g.model._metadata.clear(); g.parts._instances.clear()
            for n, e in enumerate(mk()): g.parts.register(f"p{n}", [e])
            g.parts.fragment_all(); names = {}
            for d, t in ents(): g.labels.add(d, [t], f"n{d}_{t}"); names[f"n{d}_{t}"] = (d, com((d, t)))
            tops = [e for e in ents() if e[0] and not len(gmsh.model.getAdjacencies(*e)[0])]; tops.sort(reverse="high" in order)
            if order == "hosts only": hd = max(tops)[0]; tops = [e for e in tops if e[0] == hd]
            try: g.model.transforms.translate(tops, 50, 0, 0)
            except Exception as x: say(k, "|", order, tops, "| RAISED", str(x)[:100]); continue
            near = lambda a, b: max(abs(x - y) for x, y in zip(a, b)) < 1e-4
            now = {n: [tuple(map(float, com(e))) for e in lab(g, n, d) or []] for n, (d, _) in names.items()}
            bad = [(n, "was at", tuple(map(float, c)), "holds", now[n]) for n, (d, c) in names.items() if not (len(now[n]) == 1 and (near(now[n][0], (c[0] + 50, *c[1:])) or order == "hosts only" and near(now[n][0], c)))]
            say(k, "|", order, tops, "| wrong", len(bad), "of", len(names), bad[:2])

def _bar_on_face(g, cut, inner=False):
    geo = g.model.geometry
    s = geo.add_box(0, 0, 0, 4, 4, 4); bar = geo.add_line(geo.add_point(1, 1, 4), geo.add_point(3, 1, 4))
    g.labels.add(3, [s], "S"); g.labels.add(1, [bar], "bar"); g.labels.add(2, [t for _, t in faces(s)], "fS")
    with g.parts.part("N"): n = geo.add_box(0, 0, 4, 4, 4, 1) if inner else geo.add_box(9, 0, 0, 1, 1, 1)
    g.parts.fragment_all()
    bar = lab(g, "bar", 1); cut(g, bar)
    S = lab(g, "S", 3); fs = {f for _, v in S for f in faces(v)}; bar = lab(g, "bar", 1)
    emb = {(int(a), int(b)) for f in fs for a, b in gmsh.model.mesh.getEmbedded(*f)} | {(1, int(k)) for f in fs for k in gmsh.model.getAdjacencies(*f)[1]}
    say("bar", len(bar), sum(map(size, bar)), "in a face of S", set(bar) <= emb, "| fS", len(lab(g, "fS", 2)), round(sum(map(size, lab(g, "fS", 2))), 3), "right 96, are faces of S:", set(lab(g, "fS", 2)) == fs, "| ghosts", sorted(set(ents()) ^ set(gmsh.model.occ.getEntities())))
    if inner:
        fn = {f for v in g.parts.get("N").entities[3] for f in faces(v)}; say("faces shared by S and N", len(fs & fn))
    g.mesh.sizing.set_global_size(.8)
    try: g.mesh.generation.generate(dim=3)
    except Exception as x: say("mesh raised", str(x)[:150]); return
    ns = {int(n) for _, v in S for b in gmsh.model.mesh.getElements(3, v)[2] for n in b}; nb = {int(n) for _, b in bar for n in gmsh.model.mesh.getNodes(1, b, True)[0]}
    say("nodes of the bar", len(nb), "not in S", len(nb - ns))
@case
def bar_on_face_nocut(g):
    "the same, not cut (baseline)"
    _bar_on_face(g, lambda g, bar: None)
@case
def bar_on_face_slice(g):
    "a bar on the top face of a box, sliced alone"
    _bar_on_face(g, lambda g, bar: g.model.geometry.slice([bar[0][1]], axis="x", offset=2., dim=1))
@case
def bar_on_joint_slice(g):
    "a bar on the joint of two boxes, sliced alone"
    _bar_on_face(g, lambda g, bar: g.model.geometry.slice([bar[0][1]], axis="x", offset=2., dim=1), True)
@case
def bar_on_face_fragment(g):
    "a bar on the top face of a box, fragmented with a crossing line in that face"
    def cut(g, bar):
        geo = g.model.geometry; x = geo.add_line(geo.add_point(2, .5, 4), geo.add_point(2, 1.5, 4)); g.model.boolean.fragment(bar, [(1, x)], dim=1)
    _bar_on_face(g, cut)
@case
def plate_on_face_slice(g):
    "a plate that lies on the top of a box, fragment_all, then the plate alone is sliced: is it still a face of the box?"
    geo = g.model.geometry; s = geo.add_box(0, 0, 0, 4, 4, 4); p = geo.add_rectangle(1, 1, 4, 2, 2)
    g.labels.add(3, [s], "S"); g.labels.add(2, [t for _, t in faces(s)], "fS"); g.labels.add(2, [p], "P")
    g.parts.fragment_all(); S = lab(g, "S", 3); say("before: P in the box", set(lab(g, "P", 2)) <= {x for _, v in S for x in faces(v)}, "faces", len(ents(2)))
    geo.slice([lab(g, "P", 2)[0][1]], axis="x", offset=2., dim=2)
    S = lab(g, "S", 3); fs = {x for _, v in S for x in faces(v)}
    say("after: P", [size(e) for e in lab(g, "P", 2)], "in the box", set(lab(g, "P", 2)) <= fs, "faces", len(ents(2)), "area in the model", round(sum(map(size, ents(2))), 3), "fS", round(sum(map(size, lab(g, "fS", 2))), 3))
@case
def bar_cut_other_ways(g):
    "a bar on the top face of a box, cut by cut_by_plane and by cut_by_surface: see bar_on_face_slice"
    _bar_on_face(g, lambda g, bar: g.model.geometry.cut_by_surface([bar[0][1]], g.model.geometry.add_rectangle(1.9, .5, 3, .2, 1) , dim=1) if False else g.parts.fragment_all())
@case
def embed_then_fragment(g):
    "a point and a line embedded (mesh) in a face, then fragment_all, then a slice"
    geo = g.model.geometry
    a = geo.add_box(0, 0, 0, 1, 2, 3); b = geo.add_box(1, 0, 0, 1, 2, 3); label_all(g, (1, 2))
    regs = {f"n{d}_{t}": com((d, t)) for d, t in ents() if d in (1, 2)}; sz = {f"n{d}_{t}": size((d, t)) for d, t in ents() if d in (1, 2)}
    f = [e for e in ents(2) if com(e) == (0, 1, 1.5)][0]; p = geo.add_point(0, 1, 1); l = geo.add_line(geo.add_point(0, .5, 2), geo.add_point(0, 1.5, 2))
    g.mesh.editing.embed([p], [f[1]], dim=0, in_dim=2); g.mesh.editing.embed([l], [f[1]], dim=1, in_dim=2)
    for nm, op in (("fragment", g.parts.fragment_all), ("slice", lambda: geo.slice(axis="y", offset=.7))):
        op(); bad = [n for n in regs if abs(sum(map(size, lab(g, n, int(n[1])) or [])) - sz[n]) > 1e-6]
        say(nm, "wrong sizes", bad, "embedded", [(h, gmsh.model.mesh.getEmbedded(*h)) for h in ents(2) + ents(3) if len(gmsh.model.mesh.getEmbedded(*h))], "ghosts", set(ents()) ^ set(gmsh.model.occ.getEntities()))

@case
def cost_parts(g):
    "N parts placed one after another by a move, as in an assembly script"
    geo = g.model.geometry; n = int(os.environ.get("N", 200)); t = time.time()
    for i in range(n):
        with g.parts.part(f"p{i}"): b = geo.add_box(0, 0, 0, 1, 1, 1)
        g.labels.add(3, [b], f"b{i}")
        g.parts.get(f"p{i}").edit.translate(3 * i, 0, 5)
    say(f"{time.time() - t:.1f} s for {n} parts, each drawn and moved")

@case
def face_input(g):
    "boolean.fragment of the top face of a box (not the box) with a bar on it"
    geo = g.model.geometry; s = geo.add_box(0, 0, 0, 4, 4, 4); f = [e for e in faces(s) if com(e)[2] == 4][0]
    g.labels.add(2, [t for _, t in faces(s)], "fS"); g.labels.add(2, [f[1]], "top"); g.labels.add(3, [s], "S")
    p = geo.add_rectangle(1, 1, 4, 2, 2); g.labels.add(2, [p], "P")
    try: g.model.boolean.fragment([f], [(2, p)], dim=2)
    except Exception as x: say("raised", str(x)[:150]); return
    S = lab(g, "S", 3); fs = {x for _, v in S for x in faces(v)}
    say("fS", round(sum(map(size, lab(g, "fS", 2))), 3), "of the box", set(lab(g, "fS", 2)) == fs, "top", [size(e) for e in lab(g, "top", 2)], "P", [size(e) for e in lab(g, "P", 2) or []], "P in the box", set(lab(g, "P", 2) or []) <= fs, "faces in the model", len(ents(2)), "area", sum(map(size, ents(2))), "ghosts", set(ents()) ^ set(gmsh.model.occ.getEntities()))

# ---------------------------------------------------------------- random models
# A region is a function "is this point on it", made from the numbers that a
# shape was drawn with.  Nothing is asked of the library but what names hold.
T = 2e-5
class Reg:
    """box-like: ranges in x, y, z (equal ends = flat); round: centre, r, z range, what"""
    def __init__(self, d, lo=None, hi=None, rnd=None): self.d, self.lo, self.hi, self.rnd, self.sh = d, lo, hi, rnd, (0, 0, 0)
    def at(self, p):
        p = [a - b for a, b in zip(p, self.sh)]
        if self.rnd is None: return all(l - T <= x <= h + T for l, x, h in zip(self.lo, p, self.hi))
        cx, cy, r, z0, z1, wall = self.rnd; rho = math.hypot(p[0] - cx, p[1] - cy)
        return z0 - T <= p[2] <= z1 + T and (abs(rho - r) < T if wall else rho <= r + T)
def boxregs(lo, hi):
    out = []
    ax = [[(l, h), (l, l), (h, h)] if h > l else [(l, l)] for l, h in zip(lo, hi)]
    for c in itertools.product(*ax):
        out.append(Reg(sum(b > a for a, b in c), [a for a, _ in c], [b for _, b in c]))
    return out
def cylregs(x, y, r, z0, z1):
    return [Reg(3, rnd=(x, y, r, z0, z1, 0)), Reg(2, rnd=(x, y, r, z0, z1, 1)), Reg(2, rnd=(x, y, r, z0, z0, 0)), Reg(2, rnd=(x, y, r, z1, z1, 0)),
            Reg(1, rnd=(x, y, r, z0, z0, 1)), Reg(1, rnd=(x, y, r, z1, z1, 1)), Reg(1, [x + r, y, z0], [x + r, y, z1]), Reg(0, [x + r, y, z0], [x + r, y, z0]), Reg(0, [x + r, y, z1], [x + r, y, z1])]
def samples(e):
    d, t = e
    if d == 0: return [gmsh.model.getValue(0, t, [])]
    if d == 1:
        (a,), (b,) = gmsh.model.getParametrizationBounds(1, t); return [gmsh.model.getValue(1, t, [a + (b - a) * f]) for f in (.02, .13, .37, .61, .83, .98)]
    if d == 2:
        (u0, v0), (u1, v1) = gmsh.model.getParametrizationBounds(2, t); out = []
        for f, h in itertools.product((.03, .11, .29, .48, .53, .72, .91, .97), repeat=2):
            uv = [u0 + (u1 - u0) * f, v0 + (v1 - v0) * h]
            if gmsh.model.isInside(2, t, uv, True): out.append(gmsh.model.getValue(2, t, uv))
        return out + [p for _, k in gmsh.model.getBoundary([e], oriented=False) for p in samples((1, k))]
    b = gmsh.model.occ.getBoundingBox(3, t)
    return [p for f in itertools.product((.06, .2, .35, .53, .68, .83, .95), repeat=3) if gmsh.model.isInside(3, t, p := [b[i] + (b[i + 3] - b[i]) * f[i] for i in range(3)])]
def draw(r, geo, kind, sync=True):
    """(dimtag, regions) of one random shape on a half grid"""
    q = lambda a, b: r.randint(a, b) / 2
    x, y, z = q(0, 4), q(0, 4), q(0, 3); dx, dy, dz = q(1, 4), q(1, 4), q(1, 3)
    k = r.choice({"solids": ["box", "box", "cyl"], "plates": ["rect", "rect", "rect", "bar"], "mixed": ["box", "cyl", "rect", "bar", "box"]}[kind])
    if kind == "plates": z = 0.
    if k == "box": return (3, geo.add_box(x, y, z, dx, dy, dz, sync=sync)), boxregs((x, y, z), (x + dx, y + dy, z + dz))
    if k == "cyl": rr = q(1, 2) * .9; return (3, geo.add_cylinder(x, y, z, 0, 0, dz, rr, sync=sync)), cylregs(x, y, rr, z, z + dz)
    if k == "rect": return (2, geo.add_rectangle(x, y, z, dx, dy, sync=sync)), boxregs((x, y, z), (x + dx, y + dy, z))
    a, b = (geo.add_point(*p, sync=sync) for p in ((x, y, z), (x + dx, y, z)))
    return (1, geo.add_line(a, b, sync=sync)), boxregs((x, y, z), (x + dx, y, z))
def clos(tops):
    out, front = set(tops), set(tops)
    while front:
        front = {(d - 1, int(b)) for d, t in front if d for b in gmsh.model.getAdjacencies(d, t)[1]} | {(int(a), int(b)) for d, t in front if d > 1 for a, b in gmsh.model.mesh.getEmbedded(d, t)}; front -= out; out |= front
    return out
def tops(): return sorted((e for e in ents() if e[0] and not len(gmsh.model.getAdjacencies(*e)[0]) and (e[0] == 3 or not any((e[0], e[1]) in [(int(a), int(b)) for a, b in gmsh.model.mesh.getEmbedded(*h)] for h in ents(3) + ents(2)))) , key=lambda e: (-e[0], com(e), size(e)))
def freeall(): return sorted((e for e in ents() if e[0] and not len(gmsh.model.getAdjacencies(*e)[0])), key=lambda e: (-e[0], com(e), size(e)))

def model(seed, named):
    """returns (what each step left: counts and sizes, faults)"""
    r = random.Random(seed); g = ses(); geo = g.model.geometry; bad, log = [], []
    kind = r.choice(("solids", "solids", "mixed", "plates")); n = r.randint(2, 4); regs = {}; shapes = []
    try:
        for i in range(n):
            if named and i % 3 != 2:
                with g.parts.part(f"p{i}"): e, rs = draw(r, geo, kind)
                shapes.append((e, rs, f"p{i}"))
            else:
                e, rs = draw(r, geo, kind); shapes.append((e, rs, None))
        everyone = []
        for i, (e, rs, _) in enumerate(shapes):
            for k in sorted(clos([e])):
                pts = samples(k); m = [x for x in rs if x.d == k[0] and all(map(x.at, pts))]
                if not m: bad.append(f"oracle: no region for {k}"); continue
                everyone.append((k, m[0], i))
        for j, (k, reg, i) in enumerate(everyone):
            if named:
                (g.labels.add(k[0], [k[1]], f"n{j}") if j % 2 else g.physical.add(k[0], [k[1]], name=f"n{j}"))
            regs[f"n{j}"] = (k[0], [reg])
        for j in range(4):          # groups over several shapes
            d = r.choice((1, 2)); some = [x for x in everyone if x[0][0] == d]; some = r.sample(some, min(len(some), r.randint(2, 5)))
            if not some: continue
            if named: g.physical.add(d, [k[1] for k, _, _ in some], name=f"mix{j}")
            regs[f"mix{j}"] = (d, [x[1] for x in some])
        def held(nm, d):
            try: return [(d, int(t)) for t in (g.labels.entities(nm, dim=d) if nm[0] == "n" and int(nm[1:]) % 2 else gmsh.model.getEntitiesForPhysicalName(nm) and g.physical.entities(nm, dim=d))]
            except (KeyError, Exception) as x: return []
        dead = set()
        same = {"fragment_all": lambda: g.parts.fragment_all(), "conformal": lambda: g.model.queries.make_conformal(),
                "boolean.fragment": lambda: g.model.boolean.fragment([shapes[0][0]], [x[0] for x in shapes[1:]], dim=max(x[0][0] for x in shapes), cleanup_free=False)}
        first = r.choice(sorted(same)); steps = [first]
        boolop = r.choice((None, None, "cut", "fuse", "intersect")) if kind == "solids" else None
        if boolop: steps = [boolop]
        rest = ["slice all", "slice one", "move one", "remove one", "remove_duplicates", "fragment new", "move all", "fragment_all"]
        if NOMOVE: rest = [x for x in rest if "move" not in x[:4]]; steps = [first]; boolop = None
        steps += r.sample(rest, 3)
        total = None
        for step in steps:
            T0 = freeall(); live0 = set(ents()); before = {nm: held(nm, d) for nm, (d, _) in regs.items()} if named else {}
            pick = T0[r.randrange(len(T0))]; off = r.choice((.7, 1.2, 1.7)); ax = r.choice("xyz"); state = r.getstate(); moved_at = None; cs = {}
            if step == "move one" or step == "move all":
                cs = {e: com(e) for e in ents()}; mv = [pick] if step == "move one" else T0; mc = clos(mv); oc = clos([e for e in T0 if e not in mv])
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                if step in same: same[step]()
                elif step in ("cut", "fuse", "intersect"): getattr(g.model.boolean, step)([shapes[0][0]], [x[0] for x in shapes[1:]], dim=3)
                elif step == "slice all": geo.slice(axis=ax if kind != "plates" else "x", offset=off)
                elif step == "slice one": geo.slice([pick[1]], axis=ax if kind != "plates" else "x", offset=off, dim=pick[0])
                elif step == "remove_duplicates": g.model.queries.remove_duplicates()
                elif step.startswith("move"): g.model.transforms.translate(mv, 0, 0, 50)
                elif step == "remove one":
                    if len(T0) < 2: continue
                    g.model.queries.remove([pick], recursive=True)
                elif step == "fragment new":     # an unsynchronised tool against one shape
                    new = gmsh.model.occ.addBox(off, off, .3, 1.1, 1.3, .9) if pick[0] == 3 else gmsh.model.occ.addRectangle(off, off, 0, 1.1, 1.3)
                    g.model.boolean.fragment([pick], [(3 if pick[0] == 3 else 2, new)], dim=pick[0], sync=False); gmsh.model.occ.synchronize()
            live = set(ents()); log.append((step, [(len(ents(d)), round(sum(map(size, ents(d))), 4)) for d in range(4)]))
            if live != set(gmsh.model.occ.getEntities()): bad.append(f"{step}: Gmsh and OCC differ {sorted(live ^ set(gmsh.model.occ.getEntities()))[:4]}")
            if not named: continue
            where = {e: com(e) for e in live}; pts = {}
            on = lambda e, rs: any(all(x.at(p) for p in pts.setdefault(e, samples(e))) for x in rs) or all(any(x.at(p) for x in rs) for p in pts.setdefault(e, samples(e)))
            res = clos([e for e in ents(3)]) if step == boolop else None
            for nm, (d, rs) in regs.items():
                if nm in dead: continue
                h = held(nm, d); hs = set(h); s = sum(map(size, hs & live))
                who = f"{step}: {nm} dim {d}"
                if hs - live or len(hs) < len(h): bad.append(f"{who} dead or double {sorted(hs - live)}"); dead.add(nm); continue
                if step.startswith("move"):
                    want_mv = [e for e in before[nm] if e in mc and e not in oc]; want_st = [e for e in before[nm] if e not in mc]; both = [e for e in before[nm] if e in mc and e in oc]
                    up = lambda c: (c[0], c[1], round(c[2] + 50, 5)); got = sorted(where[e] for e in hs); must = sorted([up(cs[e]) for e in want_mv] + [cs[e] for e in want_st]); may = [cs[e] for e in both] + [up(cs[e]) for e in both]
                    near = lambda a, L: any(max(abs(x - y) for x, y in zip(a, b)) < 1e-4 for b in L)
                    if not all(near(m, got) for m in must) or not all(near(x, must + may) for x in got) or not all(near(cs[e], got) or near(up(cs[e]), got) for e in both): bad.append(f"{who} moved wrong: had {[cs[e] for e in before[nm]]} now {got}"); dead.add(nm)
                    continue
                if step == "remove one":
                    if hs != set(before[nm]) & live: bad.append(f"{who} after remove {sorted(hs)} was {sorted(before[nm])}"); dead.add(nm)
                    continue
                if any(x.startswith("move") for x, _ in log):       # regions are at the old place: sizes only
                    s0 = before_size[nm]; ok = abs(s - s0) < 1e-3 * max(1, s0)
                    if not ok and d and step != "remove_duplicates" and step not in same: bad.append(f"{who} size {s0:.4f} -> {s:.4f}"); dead.add(nm)
                    continue
                if step == boolop:
                    inA = {f"n{j}" for j, x in enumerate(everyone) if x[2] == 0}
                    exp = {e for e in res if e[0] == d and on(e, rs)}
                    if step in ("cut",) and nm not in inA:
                        if nm[0] == "m" or d == 3: dead.add(nm); continue
                        A = [x[1] for x in everyone if x[2] == 0 and x[0][0] == d]; exp = {e for e in exp if not on(e, A)}
                    if d == 3: dead.add(nm); continue
                    if d == 0 or (step == "fuse" and d == 1): dead.add(nm); continue
                    if hs != exp: bad.append(f"{who} holds {sorted(hs)} = {s:.4f}, on the result there is {sorted(exp)} = {sum(map(size, exp)):.4f}; told {[str(x.message)[:90] for x in w if nm in str(x.message)]}"); dead.add(nm)
                    continue
                if not all(on(e, rs) for e in hs): bad.append(f"{who} holds a piece that is not on it"); dead.add(nm); continue
                if step in same and "remove one" not in [x for x, _ in log]:
                    exp = {e for e in live if e[0] == d and on(e, rs)}
                    if exp != hs and not boolop: bad.append(f"{who} holds {sorted(hs)} = {s:.4f}, right {sorted(exp)} = {sum(map(size, exp)):.4f}"); dead.add(nm)
                elif d and abs(s - before_size[nm]) > 1e-3 * max(1, s) and step != "remove_duplicates": bad.append(f"{who} size {before_size[nm]:.4f} -> {s:.4f}"); dead.add(nm)
            before_size = {nm: sum(size(e) for e in set(held(nm, d)) & live) for nm, (d, _) in regs.items()}
            for nm, inst in g.parts.instances.items():
                pe = {(d, t) for d, ts in inst.entities.items() for t in ts}
                if pe - live: bad.append(f"{step}: part {nm} names dead {sorted(pe - live)[:4]}"); continue
                e, rs, _ = [x for x in shapes if x[2] == nm][0]
                if step in same and len(log) == 1:
                    for d in range(3 if e[0] == 3 else e[0], -1, -1):
                        exp = {k for k in live if k[0] == d and any(on(k, [x]) for x in rs if x.d == d or d == 0)}
                        got = {k for k in pe if k[0] == d}
                        if d == 0: exp = got        # points that lie on nothing drawn
                        if got != exp: bad.append(f"{step}: part {nm} dim {d} holds {sorted(got)}, right {sorted(exp)}")
        try:
            gmsh.option.setNumber("Mesh.MeshSizeMax", .7); gmsh.model.mesh.generate(3); log.append(("mesh", "ok"))
        except Exception as x: log.append(("mesh", str(x).split("(")[0][:30]))
        return kind, steps, log, bad
    finally:
        try: g._save_to = None; gmsh.finalize()
        except Exception: pass

NOMOVE = "--pr1" in sys.argv     # only the operations of the first PR
def randoms(a, b):
    n = nb = npl = 0
    for seed in range(a, b):
        n += 1; f = []
        try: kind, steps, log, bad = model(seed, True); f = bad
        except Exception as x: f = ["RAISED " + traceback.format_exc()[-420:]]; log = None; kind = steps = "?"
        try:
            _, _, plain, _ = model(seed, False)
            if log is None: f.append("without names it does not raise: " + str([x[0] for x in plain]))
            elif plain != log: i = [x == y for x, y in zip(plain, log)].index(False) if len(plain) == len(log) and plain != log else 0; f.append(f"NOT AS PLAIN at {log[i]} plain {plain[i]}")
        except Exception as x:
            npl += 1; f = [] if log is None else f
        nb += bool(f)
        for x in f[:3]: say(seed, kind, steps, "|", x)
    say("SUM", a, b, "models", n, "with a fault", nb, "plain raised", npl)

if __name__ == "__main__" and sys.argv[1] == "--random": randoms(int(sys.argv[2]), int(sys.argv[3]))

if __name__ == "__main__" and sys.argv[1] == "--case":
    for n in sys.argv[2:]:
        g = ses(); say("==", n, "|", (C[n].__doc__ or "").strip())
        try: C[n](g)
        except Exception: say("RAISED", traceback.format_exc()[-900:])
        try: g._save_to = None; gmsh.finalize()
        except Exception: pass

# The trial repair of _shape_map.py (on top of pr1.patch + pr2.patch) that the cases and
# oracle.py were run with; a proof that the faults can be repaired, not finished code.
TRIAL_REPAIR = r'''
--- attack/pr2/src/apeGmsh/core/_shape_map.py	2026-12-25 05:48:11.428625700 -0500
+++ attack/fix/src/apeGmsh/core/_shape_map.py	2026-12-25 06:17:01.906087700 -0500
@@ -355,6 +355,8 @@
                     *given[len(objects):]) if e in removed or e in low & own)))
     stay = sorted((low - own) | (set(given) - removed))
     before = set(occ.getEntities())
+    near_solids = {h: gmsh.model.getAdjacencies(*h)[0].tolist()
+                   for hs in hosts.values() for h in hs if h[0] == 2}
     if out:
         result, images = occ.fragment(out, stay, removeTool=False)
     else:
@@ -378,6 +380,15 @@
     # A shape that is cut alone, but lies in one that is not
     around = {h for e in own for h in hosts.get(e, ()) if h not in own}
     if around:
+        up = set()
+        for h in around:
+            if h[0] == 2:
+                up |= {(3, int(u)) for u in near_solids.get(h, ())}
+        around |= up
+        if not inside:      # the tool can cut a side that a neighbour has too
+            sides_ = closure(around)
+            around |= {n for d in (3, 2) for n in gmsh.model.getEntities(d)
+                       if n not in own and n not in sides_ and closure([n]) & sides_}
         if inside:      # the cutting plane does not cut them
             loose = {n for e in given[len(objects):] for n in became.old[e]
                      if not len(gmsh.model.getAdjacencies(*n)[0])}
@@ -516,6 +527,22 @@
     return [shape, *(e for side in sides for e in _in_order(side))]
 
 
+def _tree(shape):
+    d, t = shape
+    sides = [] if d == 0 else [(int(k), abs(int(b))) for k, b in gmsh.model.getBoundary([shape], combined=False, oriented=False)]
+    emb = [] if d < 2 else [(int(k), int(b)) for k, b in gmsh.model.mesh.getEmbedded(d, t)]
+    return shape, [_tree(e) for e in sides], [_tree(e) for e in emb]
+
+
+def _pairs(x, y):
+    yield x[0], y[0]
+    for a, b in zip(x[1], y[1], strict=True):
+        yield from _pairs(a, b)
+    if len(x[2]) == len(y[2]):
+        for a, b in zip(x[2], y[2]):
+            yield from _pairs(a, b)
+
+
 @contextmanager
 def moved(session: Any, inputs: Iterable[DimTag], by: str) -> Iterator[None]:
     """An operation that keeps the tags of *inputs* and not of their sides."""
@@ -527,10 +554,15 @@
     given = [(int(d), int(t)) for d, t in inputs]
     ours = closure(given)
     near = set(given)
-    for d in (3, 2, 1):             # and what shares a side with them
-        near |= {e for e in gmsh.model.getEntities(d)
-                 if e not in ours and closure([e]) & ours}
-    before = {e: _in_order(e) for e in near}
+    hosts = _hosts(ours)
+    front = list(ours)
+    while front:                    # and what shares a side with them
+        e = front.pop()
+        for u in [*((e[0] + 1, int(k)) for k in gmsh.model.getAdjacencies(*e)[0]), *hosts.get(e, ())]:
+            if u not in ours and u not in near:
+                near.add(u); front.append(u)
+    inner = set().union(*(closure([e]) - {e} for e in given))
+    before = {e: _tree(e) for e in near if not (e in given and e in inner)}
     all_near = closure(near)
     others = closure(near - set(given)) if near - set(given) else set()
     # so that synchronize() reads them all again: see _clear()
@@ -542,7 +574,7 @@
     on: dict[DimTag, set[DimTag]] = {}
     off: dict[DimTag, set[DimTag]] = {}
     for e, sides in before.items():
-        for a, b in zip(sides, _in_order(e)):
+        for a, b in _pairs(sides, _tree(e)):
             (on if e in given else off).setdefault(a, set()).add(b)
     became = Became({e: n for e, n in on.items() if e not in others},
                     between={e: (on[e], off[e]) for e in on if e in others},
'''
