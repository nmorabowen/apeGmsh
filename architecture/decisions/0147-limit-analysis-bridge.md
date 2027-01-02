# ADR 0147 — Limit analysis in apeGmsh: a problem file from `FEMData`, a short run script, and bounds only from certificates

**Status:** Proposed (2027-01-01). Text only, no code. The maintainer accepts it (ADR 0121 D4). The owner answered Q1 to Q4 on 2027-01-02.

**Owner:** nmora

**Fork companions:** program issue nmorabowen/OpenSees#1118 and the fork's
`Ladruno_implementation/237_ladruno_limit_analysis_adr.md` ("ADR 237"), whose §17.2 asks for this ADR.
`Ladruno_implementation/237f_limit_files.md` ("the files page") gives the layout of the problem file.
`tests/limit_interface.md` ("the contract") gives the meaning of every field. **The engine, part 1, is fork PR
nmorabowen/OpenSees#1696, merged into `ladruno` on 2027-01-01** (`3a069389c`). No fork release contains it yet.

**Will amend, when accepted,** [ADR 0112](0112-files-are-the-model-and-a-read-only-app.md) D1 (one more
file, D1 here). **Departs** from ADR 0112 D2 and from ADRs 0023 and 0113 for that file's version key (D4), and from
[ADR 0121](0121-charter-v2-b-with-amendments.md) D3, D4 and invariant 9 for the place of the stock refusal (D5).
The pointers land in the PR that accepts this ADR. **Builds on** ADRs 0114, 0122, 0131, 0133, 0134, 0136
and the charter's P3, P4 and P9. **Supersedes** nothing.

## Context

The fork is adding `limitAnalysis`, a command for 3D limit analysis of perfectly plastic solids with
associated flow. It looks for a Lower and an Upper of one load multiplier, `lambda`.

- **Part 1** (#1696) reads a problem file `<stem>.la.h5`, checks it and exports the conic program. Its
  sub-commands are `problem`, `export`, `info` and `reset`. It does not solve.
- **Part 2** is being written (nmorabowen/OpenSees#1805). It will solve both programs and write `.ladruno`. Its solve
  steps (nmorabowen/OpenSees#1772) and its results page (nmorabowen/OpenSees#1794) are merged in the fork.
- **The checker** is a Python program in the fork's tests, independent of the engine. It reads a problem
  and a result and writes a certificate. **A number is a bound only after the checker certifies it.**

Three facts shape the decisions below.

1. **The engine uses no OpenSees model.** It needs no node, element, material, pattern or analysis object.
   Mesh, strengths, loads, supports, footings and queries are all in the problem file.
2. **`FEMData` holds only the mesh.** Nothing in it says what the strength is, which load `lambda`
   multiplies, which wall is a symmetry plane, or what the footing may do. The user must declare these.
3. **The engine cannot tell a wrong model from a right one.** The contract says that "who writes the mesh
   answers for it". Each change below gave a valid file that the engine loaded without a message. The
   programs were then solved outside OpenSees. **The values are solver estimates on coarse meshes, not
   bounds**; they only show the size of the error. At the values marked * the solver stopped at reduced accuracy.

| Model | Change | Lower estimate | Upper estimate |
|---|---|---|---|
| strip footing | none | 4.68 | 5.33 |
| | footing restraints left out | 1.18* | 1.86 |
| | far wall `free` instead of `fixed` | 3.93 | 4.46 |
| one eighth of a square footing | none | 3.93* | 6.24 |
| | footing restraints left out | 0.39* | 1.77 |
| | load of the whole footing on the eighth | 0.49* | 0.78 |

Throwaway prototypes of D2 to D4 were run for this ADR. They are not in the repository. Their results are quoted
where a decision rests on them.

## Decision

```text
 FEMData (session or model.h5)  +  declarations (names, never tags)
                       │
                       ▼
              LimitProblem  ── D3: what the engine cannot see is refused or reported here
                       │
                       ▼
      <stem>.la.h5  +  <stem>.py or <stem>.tcl         D1, D4
                       │
                       ▼
   Ladruno fork: limitAnalysis  ──►  programs today; <stem>.ladruno after part 2
                       │
                       ▼
   the fork's checker  ──►  certificates  ──►  results.limit (D6, waits for the fork)
```

### D1 — The problem file is written by its own call, without an OpenSees deck

- **`problem.write("runs/footing.la.h5")`** writes the problem file at the path the user gives. Nothing else
  writes one, and no session run leaves one by itself. The name must end in `.la.h5`. The call returns a
  report (D3) with the problem's hash.
- **`problem.py("runs/footing.py")`** and **`problem.tcl("runs/footing.tcl")`** write
  `runs/footing.la.h5` and a run script beside it. The script holds:
  1. a banner of its own, so that it is never taken for an `apeSees` deck, and comments with the report of D3;
  2. a check that the build has `limitAnalysis`. If not, it stops with an error that names the Ladruno fork
     and the command, before anything else. The Python script tries `opensees`, the fork's module, and then
     `openseespy.opensees`, and takes the first one that has the command. The `apeSees` decks import only the second,
     which binds the stock module on a machine that has both;
  3. `limitAnalysis problem -file <path>`, with the path anchored to the script's folder as in ADR 0134 D1,
     and a comparison of the hash it returns with the hash written in the script;
  4. one `limitAnalysis export` line per query and formulation. `formulations=` chooses them; the default is
     `lower.p1d-vertex.v0` and `upper.p2d-jump-bernstein.v0`. Output names follow the files page.
- **The default Upper has a limit.** The engine refuses it when a region has `alpha` of `1/sqrt(12)` or more. `from_c_phi`
  (D3) stays below that, but `alpha` can be given directly. `py()` and `tcl()` then refuse before writing, name the
  region and point to `formulations=`.
- **What the user runs** is that script: `python footing.py`, or `OpenSees footing.tcl`, with a fork build.
  Until part 2 the result is two program files for a solver outside OpenSees. The solve lines are added by
  an amendment when part 2 fixes their syntax.
- **Together or not at all.** Everything that apeGmsh checks is checked before either file is written. The problem file
  is written to a temporary name and moved into place, then the script. If the script cannot be written, an older
  script beside the new problem stops at its hash comparison.
- **Overwriting.** Every change of mesh, strength or load gives another hash, and a rerun must not need a flag for it:
  - same hash already there: the file is left as it is;
  - another limit problem there: replaced, and the report names the old hash. It is refused only when a certificate beside
    it names the old hash, because that certificate would lose its problem. `overwrite=True` replaces it all the same;
  - any other file there: refused, always. The files page refuses unknown names, so today the file cannot say who wrote it, and
    ADR 0134's rule, which reads a `GENERATOR`, cannot be used;
  - a script is replaced if it starts with this writer's banner, which says not to edit it. Any other script is refused.
- **Emission only, serial only.** apeGmsh does not call `limitAnalysis` in its own process, and there is
  no per-rank form. The engine refuses OpenSeesSP and OpenSeesMP, holds one problem per process, and forgets
  it at `wipe`. This follows ADR 0121 D2.
- **`model.h5` does not carry the declarations**, unlike those of ADR 0134 D2. The problem file is the full record of the
  problem as the engine sees it. What the user declared as `c`, `phi`, the match and `part=` is in the user's script, the
  report and the comments of the run script, and in the file once the fork has the group of Q3. To write a problem again, run the script that declared it, with the session's
  `FEMData` or with `FEMData.from_h5`.

*Rejected: a sidecar of the `apeSees` deck, as in ADR 0134.* A particle set belongs to a deck that also
has the grid, the time step and the materials. Here the deck would have nothing of its own. In a probe, `ops.tcl` on
the example's mesh, with a model and nothing else, gave 2,457 lines, of which 2,455 were nodes that the engine never
reads. It would also suggest that the deck's materials and loads are used.
*Rejected: no script, or none before part 2.* Most rules of the contract are checked by the engine alone (D3), and the script
is the user's way to that check.

### D2 — The interface is `LimitProblem`, a class of `apeGmsh.opensees.limit`

It takes a `FEMData` and names. It lives in `src/apeGmsh/opensees/limit.py`, with its parts in
`opensees/_limit/`. It imports no gmsh and depends only on `FEMData` (P3, P9).

**Proposed interface, not existing code.** The geometry and mesh lines are today's API and were run. The declarations
were run against a prototype, which has no `py()`: its record (1,351 tets) was written with the fork's own file writer.
The engine at `b116078f8`, the head that was merged, loaded that file, returned the prototype's hash and exported both programs.

```python
from apeGmsh import apeGmsh
from apeGmsh.opensees.limit import DruckerPragerStrength, LimitProblem      # proposed

WIDTH, SIDE, DEPTH, SIZE, TOL = 2.0, 5.0, 4.0, 0.9, 1e-6            # m; one quarter is modelled
X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
ORIGIN, FAR = (0.0, 0.0, 0.0), (SIDE, SIDE, -DEPTH)

with apeGmsh(model_name="footing", units="kN_m_s") as g:
    g.model.geometry.add_box(0, 0, -DEPTH, SIDE, SIDE, DEPTH, label="soil")
    g.model.geometry.add_rectangle(0, 0, 0, WIDTH / 2, WIDTH / 2, label="plate")
    g.model.boolean.fragment("soil", "plate")
    g.physical.add_volume("soil", name="Soil")

    def faces(point, normal):
        return g.model.select(None, dim=2).on_plane(point, normal, tol=TOL)

    top = faces(ORIGIN, Z)
    plate = top.in_box((-TOL, -TOL, -TOL), (WIDTH / 2 + TOL, WIDTH / 2 + TOL, TOL))
    plate.to_physical("Plate")
    (top - plate).to_physical("Ground")
    faces(ORIGIN, X).to_physical("SymX")
    faces(ORIGIN, Y).to_physical("SymY")
    (faces(FAR, X) | faces(FAR, Y) | faces(FAR, Z)).to_physical("Far")
    g.mesh.sizing.set_global_size(SIZE)
    g.mesh.generation.generate(dim=3)
    g.mesh.generation.set_order(2)
    fem = g.mesh.queries.get_fem_data()                             # volumes and surfaces

problem = LimitProblem(fem, name="footing")
problem.region(pg="Soil", body_fixed=(0.0, 0.0, -18.0),             # kN/m3
               strength=DruckerPragerStrength.from_c_phi(c=10.0, phi_deg=20.0, match="plane_strain"))
problem.traction(pg="Ground", fixed=(0.0, 0.0, -10.0))              # kPa
problem.boundary(pg="SymX", kind="symmetry")
problem.boundary(pg="SymY", kind="symmetry")
problem.boundary(pg="Far", kind="fixed")
problem.footing(pg="Plate", at=(0.0, 0.0, 0.0), part=1 / 4, interface="bonded")
problem.ray("bearing",                                              # lambda = total vertical force, kN
            scaled={"Plate": {"fz": -1.0}},                         # of the whole footing
            restrained={"Plate": ("ux", "uy", "rx", "ry", "rz")})
report = problem.py("runs/footing.py")                              # footing.la.h5 and footing.py
print(report)
```

- `pg=` and `label=` select as in the rest of the library. No argument takes a node or element tag, and no result needs one.
- **Two query methods**, for the query forms of contract §7:
  - `ray(id, fixed=, scaled=, restrained=, zero=)` takes **loads** `fx` to `mz` and asks for the largest `lambda` of
    `fixed + lambda scaled`;
  - `support(id, direction=)` takes a **velocity** of the footing, `ux` to `rz`, and asks for the largest power of the
    footing's resultants in that motion.

  The contract's third form, `fixed_components`, is a `ray` written in another way, so it is not offered.
- **No registry entry (fork question O6).** The class is not a `Primitive`, sends nothing through
  `command()`, allocates no tag and has no row in `model.h5`. The script is a text of its own, not a deck of the five emitters,
  but it uses the bridge's existing helpers for the build check and for quoting.
  ADR 0114 D3 and the census of ADR 0121 D4 are therefore untouched. Three parts of ADR 0136 took the same route.
  ADR 237 recommended new families; the owner decided for this form (Q1).

*Rejected: a namespace `ops.limit` with an `mpm`-style family.* A family gives tags, order among primitives, five emitters
and archive rows. A limit problem uses none of them, and `ops` would need a rule for a model that declares both a deck and a
limit problem.
*Rejected: a new package `apeGmsh.limit`.* It would need a new name in
`tests/test_loc_ratchet_escapes.py::PACKAGES_BASELINE` for a writer of fork files, and `opensees/` is already the
place for those.

### D3 — From the model to the record: derived, declared, refused, reported

**Derived from `FEMData`.** The user types none of this.

- **Elements.** All `tet10` of the snapshot, in ascending element id. Other 3D elements are refused. Node
  order changes from gmsh's to the contract's: the last two nodes of each row swap.
- **Nodes.** Only nodes of those elements, in ascending id. The engine refuses orphan nodes.
- **Facets.** Every face used by one element, in the contract's order. The owning element and the outward
  normal come from the tet, never from gmsh's surface winding.
- **Region and boundary set of each item**, by matching the members of the named groups.
- **Names and order.** A region, a set or a footing takes the name of its group or label, or the one given as `name=`.
  Each kind is written in the order of declaration. Names and order are in the hash.
- **Unit labels** from the snapshot's unit system. A `FEMData` without units is refused, as for MPM.
- **`length_scale`**: the longest side of the mesh's bounding box, the contract's own rule for its
  cases. It can be given.

**Declared by the user.**

| Declaration | Rule |
|---|---|
| `region` | every element in exactly one region; strength always given |
| strength | `VonMisesStrength(k=)` or `DruckerPragerStrength(k=, alpha=)`, the contract's own data. The bridge already has a material `DruckerPrager` with other parameters, hence the longer names; an `nDMaterial` given as strength is refused |
| `from_c_phi` | `match=` has no default. The only name today is `"plane_strain"`, the one in contract §4.4. `phi_deg=0` is refused and points to `VonMisesStrength(k=c)` |
| `boundary` | kind `free`, `fixed` or `symmetry`; one set per plane for `symmetry` |
| `traction` | a constant vector per set, in global axes: `fixed=` (fixed load) and `scaled=` (multiplied by `lambda`) |
| `region` loads | `body_fixed=` and `body_scaled=`, force per unit volume, signed. Gravity is not implied |
| `footing` | `at=` is the reference point of the moments; `part=` is the modelled fraction; `interface="bonded"` is the only law. None has a default. One boundary set per footing |
| `ray` | the contract's signs: action of the footing on the soil, so a bearing load on the ground has negative `fz` |
| domain | `box`, the only target offered (D7). `EXTERIOR_LOAD_FREE` is written as true, as in the contract's box cases; a box claim does not use it |

**What `part=` does.** Loads in a `ray` are those of the whole footing, and the writer multiplies them by `part`. This holds
for every component that the symmetry lets the footing carry, moments included; the others must be restrained. In `support`
nothing is multiplied: the direction is a velocity, and the value is the power of the modelled piece. The value for the whole
footing is that **divided** by `part`, and the report says so. For a strip, the whole footing is the slab that the model cuts
out. With half the width modelled and a load of `P` per metre on a slab `t` thick, the load is `P t` and `part` is 1/2.

**Drucker-Prager is not Mohr-Coulomb in 3D** (contract §4.1). The bridge never picks the match: the user names
it, and the report and the script repeat it with `c`, `phi`, `k` and `alpha`. By this ADR's own algebra the
plane-strain match is the cone inscribed in Mohr-Coulomb. apeGmsh draws no claim from that: a result is a
statement about the cone.

**Refused by apeGmsh, because the engine cannot see it** or sees only a part of it.

| Refusal | What it prevents |
|---|---|
| an exterior face in no declared set, with count, area and position per connected patch | a forgotten wall; a wrong label; two bodies that touch without sharing nodes, whose contact faces are then exterior |
| a face in two sets, an interior face in a set, a name that selects nothing | the same |
| a face of a named group that is no face of any element, with count and area | a footprint that was not fragmented into the soil. In a probe with two pads in one group, one of them not fragmented, the engine accepted half the footing |
| in a `ray`, a footing component not stated. Each of the six must be loaded, in `restrained=`, or in `zero=` ("zero on purpose") | a forgotten restraint, as in the Context table. In the file a missing component silently means "resultant zero" |
| `part=` missing | the load of the whole footing on a piece |
| `c` and `phi` without `match=` | a hidden choice of cone |
| a query id that is not letters, digits, `_`, `-` or `.` | ids go into file names, and Python and Tcl treat blanks differently (fork #1720) |
| a `RECORD_ARRAYS` name (D4) that the files page refuses, for instance with `:` or `/` | the engine accepts it, but the fork's converter cannot make the record that the checker reads |

**An undeclared face is never `free`.** A silent default would hide exactly the first row of this table.

**Reported, not refused.** What is plausible but may be wrong goes to the report:

- area and kind of each set; the modelled area of each footing and that area divided by `part`;
- for a footing at a `symmetry` set, the motions that break that plane's symmetry and are not restrained. On a plane normal to
  `x` these are `ux`, `ry` and `rz`. A wrong `zero=` passes the refusal above, and this line is what shows it;
- the loads of each `ray` as written. `scaled=` tractions and body forces belong to the problem and not to a query, so
  they act in every `ray` of the file and are listed under each;
- for `support`, the components without a velocity: they are held, and their reaction is free;
- for a `fixed` wall, that the result is for the stated box and that its Lower says nothing about wider ground;
- regions without weight, and the strength match;
- that the engine has not read the file yet.

Loads and supports in the `FEMData` are not read; if there are any, a warning says so, as the bridge does for definitions it
does not use. Refusing them would block the main use, a check on a finite-element model that shares the mesh.

**One check is done twice on purpose.** The writer tests that each mid-edge node is at the middle of its edge, within the
contract's `1e-9` of the longest edge. gmsh curves second-order elements to the geometry by default, and the user
should learn that without a fork build, with the element's id and the remedy: `Mesh.SecondOrderLinear = 1` before
`set_order(2)`. `g.mesh.adapt.check_straight_order2` cannot serve, because it reads the live gmsh model. A typed switch for that
option is an ordinary mesh change, outside this ADR. All other rules of the contract stay with the engine, and the
writer does not copy them.

**The problem is the body of the mesh, not of the CAD.** A straight mesh of a round footing is a polygon inside the circle: in
a coarse probe 2.74 m² instead of 3.14 m². Any bound is for the polygon, and the report says so beside the area.

**Symmetry planes.** Restraints are on global axes, so a single symmetry plane through a footing must be normal to one. The
eighth of the Context table has an oblique plane, which works because its two planes together restrain five components.
`on_plane` does not find an oblique face, so that face needs another selection.

*Rejected: reading `g.loads`, `ops.fix` and `nDMaterial`.* Loads reduce to nodal forces by default and lose the traction
field that a Lower needs. Supports are per node, and the contract needs one kind per face. A material carries
hardening and non-associated flow that the bounds do not describe.
*Rejected: accepting `tet4` and computing the midpoints.* It is valid for the contract. But those nodes
would have no id in the `FEMData`, so fields could not be paired with it. It can be added later.
*Rejected: deriving the restraints from the symmetry sets.* The contract's own strips have symmetry faces at the footing's
edges and restrain only `ux` and `ry`. An automatic rule would change those problems, and their hash. A report line does not.

### D4 — Identity: the problem hash, one rule for the order, and what is not promised

- **The identity of a problem is `PROBLEM_SHA256`** (contract §15.1). It covers the whole record. Names, unit labels,
  `length_scale` and the domain count too, so two files with the same physics can have two hashes. The writer must compute
  it, because the file must contain it. apeGmsh therefore has its own encoder. That is the only part of the contract that the
  writer implements again, besides the straightness check.
- **The file name is not in the hash, but `RECORD_ARRAYS` is.** That field is the name of the array file of the contract's
  JSON record, which the checker reads. Its value is `<name>.problem.npz`, from the problem's `name=` and not from the path, so
  the same problem has the same hash in any folder. `record_arrays=` gives another one, because the contract's cases use another
  pattern.

**What is promised about a repeated build:**

| Case | Same hash? |
|---|---|
| same `FEMData`, same declarations in the same order, same machine | yes |
| `FEMData` saved to `model.h5` and read back | yes, shown with the example |
| the mesh made again with gmsh | **not promised.** With one thread, gmsh's setting at the start of a session, probes repeated bit for bit. With 8 threads two runs differed |
| another machine, operating system or gmsh version | **not promised**, not tested |

So a mesh that must be repeated is saved as `model.h5`, and the `.la.h5` that a certificate names is kept, not
regenerated. A problem file is small: 0.3 MB for the example.

**Pairing.**

| Pair | Held by |
|---|---|
| problem and script | the hash in the script, compared at run time (D1) |
| problem and program, result, certificate | the hash that each fork file carries |
| problem and model | the order rule of D3: row `i` is the i-th id in ascending order. A reader rebuilds the arrays from the `FEMData`, compares them exactly with the file, and refuses a difference. No id map is stored |
| result and model, for the viewer | `fem_hash` in `INFO/PROVENANCE` (ADRs 0122, 0133), stamped only after the comparison above, and only if the model's node ids are 1 to N in the order of the rows: the viewer joins nodal values by id and compares no coordinates, so with other ids it would draw them at wrong nodes without a warning. `fem_hash` names the mesh, not the problem: two problems on one mesh share it |

**How the two implementations stay equal:**

1. the worked digest of contract §15.1;
2. vendored problems, with their shas as in `tests/fixtures/mpm/README.md`. apeGmsh builds the same problem from a `FEMData`
   in gmsh order and must get the same hash. The fork stores nine problems; six of them, of 6 to 48 tets, can be declared with
   D2's interface, and a prototype gave the same hash for all six. The others have a traction that varies on a face, a
   half-space target, and three sets on one footing. Because these meshes are tiny and regular, L1 also vendors one
   unstructured case of the fork's hash list and one `.la.h5`, made once with the fork's own builder and converter, with the
   command and the fork's sha written down;
3. in the fork lane, the engine reads a file that apeGmsh wrote and returns the same hash;
4. also there, a curved mesh that apeGmsh refuses is refused by the engine, with `element_curved`.

A wider comparison, made once for this ADR with the fork's case builder, will not run in CI: of 70 case meshes of at most
3,000 tets, **58 gave the contract's hash**. Of the other 12, 4 have tractions that vary linearly on a face, and 8 use the
force label `kN per slab`, which is not an apeGmsh unit.

**Version key.** The fork owns the file and its integer `FORMAT_VERSION`, 1 today. apeGmsh writes that exact version, with no
floor, shim or schema corpus. This is a named exception to ADR 0112 D2 and ADRs 0023 and 0113, as in ADR 0134 D1. apeGmsh changes
the format only through a fork PR.

### D5 — The fork dependency: what lands when

"The pin" is the fork release that `FORK_PIN` names, the build of the `live-fork` lane. Today it is `ladruno-v20261216`, older
than `limitAnalysis`. It moves in a PR of its own, through T, the coordinator of the PRs.

**Note, 2027-01-02:** the pin is now `ladruno-v20270102` (`9589ac474`), the first fork release with #1696.

| Step | Needs | Does not need |
|---|---|---|
| Problem file writer | this ADR accepted. The file format is on `ladruno` since #1696 | part 2, a fork release, a new pin |
| Run script, warrant rows | a fork release with #1696, named by the pin | part 2 |
| Solve lines in the script | part 2 in the pin; an amendment here | |
| `results.limit` | the fork's results page and its fixtures; an amendment here | |

- **Stock refusal, a departure.** ADR 0121 D3 defines a refusal as an error that apeGmsh raises. Its D4 and invariant 9 ask for
  it, with a warrant row, in the PR that adds a fork member. `LimitProblem` only writes files, which is never gated, and has
  no live path where apeGmsh could raise. So the script refuses instead, and a fork build older than `limitAnalysis` gets the
  same error. The writer lands before that, without a row, as Inventory (not warranted). It also lands before the pin, while
  ADR 237 §17.2 makes primitives wait for it. The owner allowed both (Q4).
- **The stock test.** `live-stock` runs the Python script in process and pins the error that names the fork. That lane has
  no Tcl binary, so for Tcl only the emitted text is checked there.
- **Warrant.** Two rows in `tests/opensees/warrant_rows.py`, `limitAnalysis.problem` and
  `limitAnalysis.export`. The lock's own scan for fork members looks at elements, integrators and materials, so it would
  not notice a missing row here; this ADR requires both. Until the fork tests pass in `live-fork`, the feature is Inventory.
- **What the rows prove.** That the engine accepts the file, returns its hash and exports programs. They
  prove nothing about a bound.

### D6 — Reading results: the rules now, the layout later

The fork's results layout is merged (`237f_limit_results.md`, nmorabowen/OpenSees#1794), but nothing writes it yet. **This ADR fixes no group, attribute, label or minor
version.** An amendment does, from the fork's page and its fixtures. These rules hold now, for every later slice:

1. **Two words.** A value from `.ladruno` is an **estimate**, whatever the solver status says. Only
   `value_certified`, from an accepted certificate, is called a **bound**, a Lower or an Upper.
2. **An uncertified value is shown as such**: `estimate: L=..., U=...` (ADR 237 §11.4), with the reason: not checked,
   estimate by the checker, refused by the checker, or certificate not accepted. A failed solve shows its status and no number.
3. **Lower and Upper are separate objects.** Neither is derived from the other or averaged with it.
4. **A bracket needs two accepted certificates** with the same problem hash and the same query. Its status and gap are
   recomputed from them by contract §§15.6 and 17.9, with the stretched floors given there, and never read from a bracket
   record. The status is `bracket`, `order_within_floor`, `not_comparable` or `contradiction`. Only `bracket` can have a gap, and
   `contradiction` raises an error.
5. **A certificate is accepted** only if all of this holds:
   - its classification is `certified_bound`, and its method report is valid (contract §15.9);
   - its problem hash, result hash, query, bound and formulation are those of the files at hand;
   - its checker is not one of the two reserved names, `schema-fixture` and `procedure-demo`, and its version is on a list of
     valid versions. An unknown version is not accepted. An installed apeGmsh cannot learn of a later withdrawal, so the
     version is always printed;
   - the engine accepted the problem. Checker 0.3.2 can certify a false bound for a file that the engine refuses
     (nmorabowen/OpenSees#1719, repaired in 0.3.3 by nmorabowen/OpenSees#1773). The evidence is a result that the engine wrote with
     the same problem hash, because the engine loads a problem only after its own checks. The result names its producer, but anyone
     can write that name: this rule guards against a mistake, not against a forgery.
6. **A bound carries its claim**: query, value, floor, domain claim, criterion, associated flow, interface law,
   formulation and checker version. The contract's two caps are part of it (§§7 and 17.5). An Upper holds up to its floor for
   stresses whose mean part is at most `TOL_STRESS_CAP` times its `reference_stress`. A Lower holds up to its floor against
   mechanisms whose speed ratio is at most `TOL_SPEED_CAP`.
7. **Fields are the candidate's.** The certificate does not contain the field it certified, which may differ by a
   small repair. A plot says "candidate field".

The accessor will be `results.limit`, apart from node and element selection, as `results.particles` is (ADR 0134 D4).
Until the amendment, apeGmsh offers no function that returns a limit value.

**A certificate is not a second results format** (ADR 0131). Fields and estimates come from `.ladruno` only. The certificate is a
JSON verdict on that file and holds no field.

**Who runs the checker.** apeGmsh does not run it, does not copy it and never writes a certificate. Three
versions are already withdrawn, and a copy in apeGmsh would keep an old one alive. The fork will ship it with its
releases, and the user runs it (Q2).

**What the amendment must settle:** how certificates are found or passed; where the list of valid checker versions comes from;
how the bracket and method-report rules, which the reader needs, are kept equal to the fork's; and what apeGmsh takes from the fork's page. The
page already answers the stage attribute for the bound, `KIND` (`static`), the default Upper's velocity (ten vectors per element, in
an element bucket), the spelling of names and the way back to the checker's record. Its minor version is 6, and its mesh has the element class `33030-LadrunoLimitTet10`.

### D7 — Relation to ADR 0136, and what is out of scope

**ADR 0136 needs no change.** Its driver accepts an opaque product from `run(fem, k)`, any estimator and any stop rule,
so an adaptive study can build a `LimitProblem` in each iteration. Each mesh is another problem with another hash, so
two meshes cannot form a bracket today (ADR 237 §19.2). The adaptive loop is not part of this ADR.

**The viewer refuses `.la.h5`.** It matches suffixes, and `.h5` means model, so `case.la.h5` would open as a model named
`case.la`. As soon as the writer exists, `classify` in `pairing.ts` must refuse the suffix and say that the file is a limit
problem, not a model. Showing anything of it is later work.

Out of scope:

- load combinations and interaction surfaces beyond `ray` and `support`;
- Tresca and Mohr-Coulomb strengths, and smooth or unbonded footings: the fork reserves and refuses them in version 0;
- the half-space target. The fork admits it, and a single certified Upper with fixed walls can carry that claim. But every
  version 0 bracket is for the stated box (contract §14), so this ADR gives that claim up for now;
- tractions that vary on a face, and several sets on one footing. Both are valid in the contract and can be added without a new ADR;
- mirroring a symmetric piece, for display or for loads;
- choosing, installing or configuring a conic solver (fork question O15).

## Invariants

| | Invariant | Test |
|---|---|---|
| INV-1 | The encoder gives the contract's hash | worked digest; the vendored problems of D4 |
| INV-2 | The file holds only names of the files page, in its types, as plain contiguous datasets | item-by-item comparison with the vendored `.la.h5` |
| INV-3 | Same `FEMData` and declarations, same hash, also after `model.h5` | two writes and one round trip |
| INV-4 | Every refusal of D3 is raised and names the user's group, query or footing; the loads of a `ray` are multiplied by `part` and the direction of a `support` is not | one test per row of the table and per query method |
| INV-5 | No argument of the public interface takes a node or element tag | an integer and a numpy integer given as `pg=` and as `label=` are refused |
| INV-6 | No gmsh import, no `command()` call and no new registry entry | AST test over `limit.py` and `_limit/`; the existing freeze lock |
| INV-7 | The overwrite rule of D1 holds, and a problem that apeGmsh refuses leaves no file | one test per case of the rule |
| INV-8 | The engine accepts a file from apeGmsh, returns its hash, and refuses the curved mesh that apeGmsh refuses | `live-fork` tests |
| INV-9 | The script refuses a build without `limitAnalysis`, and a problem with another hash | `live-stock` and `live-fork` tests; a tampered pair |
| INV-10 | No public name or text calls an uncertified value a bound | L1 and L3: the report, the banner and the messages. L5: one fixture per state of D6, a reserved checker name included |

## Slices

One PR each, base `main`, in this order. The owner merges.

| Slice | Scope and owned files | Gate | Needs |
|---|---|---|---|
| **L0** | This ADR as Proposed, the index, a changelog fragment. Text only | the owner merges | – |
| **A** | Acceptance: the Status, the index, the pointers in ADRs 0112, 0023, 0113 and 0121 | the owner's own act | L0 |
| **L1** | `opensees/limit.py`, `opensees/_limit/`; `write()`, the report, all refusals; `tests/opensees/limit/`, `tests/fixtures/limit/` | INV-1 to INV-7, and INV-10 for its texts. The PR also records one run of the example's file on a local fork build, as a single check and not as the test of an invariant | A |
| **L2** | `apeGmshViewer/src/main/pairing.ts`: `.la.h5` is refused by name | its unit test; `case.h5` opens as before | A |
| **P** | `FORK_PIN` to a release with #1696, its four keys together (T's PR) | `live-fork` green on the PR head | a fork release |
| **L3** | `py()` and `tcl()` in `_limit/_script.py`; two warrant rows; a guide page; a row in `docs/concepts/backend-capabilities.md`; the skill | INV-8 and INV-9 in their lanes, and INV-10 for its texts; fork tests in `tests/opensees/live/` | L1, P |
| **L4** | Amendment: the results layout, the solve lines. Text only | the owner accepts | the fork's results page merged |
| **L5** | `results.limit`: `results/_limit.py`, `results/readers/_ladruno_limit.py` | INV-10 on the fork's fixtures | L4, part 2 in the pin |

The group `PROVENANCE` (Q3) is added to the writer in a PR of its own once the fork's page lists it. That PR also says what happens when
only the group differs, since the hash does not cover it. L1 and L2 are independent of each other, and neither waits for part 2. What matters for L1: **for the same problem, a model
written by apeGmsh has the same hash as the contract's own builder, and the fork engine accepts the file.**

## Consequences

- The user declares more than in a deck: every outer face and every footing component. That is the price of an engine that
  cannot detect an omission.
- apeGmsh keeps a few dozen lines of hashing code equal to the fork's text, held by tests on both sides. The reader of D6
  will add the bracket and method-report rules.
- Until part 2 and the checker's route exist, apeGmsh can state problems but shows no collapse load.

## Questions, answered by the owner on 2027-01-02

| | Question | Answer |
|---|---|---|
| **Q1** | New `limit` families, as ADR 237 recommended (O6), or no registry entry and a class outside `ops`? | **No registry entry** (D2) |
| **Q2** | How does an apeGmsh user get and run the checker? | **The fork ships it with its releases, and the user runs it.** apeGmsh only reads certificates |
| **Q3** | Ask the fork for an optional, unhashed `PROVENANCE` group of text attributes in `.la.h5`: generator, `fem_hash`, and `c`, `phi`, the match and `part`? | **Yes, before the first fork release with the engine.** After that it would need format version 2, because a released version 1 reader refuses unknown names. L1 does not wait for it, and until the group is in the fork the writer does not write it |
| **Q4** | May the stock refusal be in the run script only, and may the file writer land before the pin and without a warrant row (D5)? | **Yes.** The writer calls no engine, so there is nothing to refuse until a script runs |

## References

- Fork: ADR 237 §§4, 5, 6, 11.4, 17.1, 17.2, 17.4, 19.2; the files page; contract §§3 to 7, 14, 15, 17.5, 17.9, 19.7; the guide
  `Ladruno_implementation/237_ladruno_limit_analysis_guide.md`; nmorabowen/OpenSees#1118, #1696, #1719, #1720, #1772, #1773.
- apeGmsh code: `src/apeGmsh/mesh/FEMData.py::FEMData.from_arrays`; `src/apeGmsh/mesh/_mesh_generation.py::_Generation.set_order`;
  `src/apeGmsh/mesh/_mesh_adapt.py::_Adapt.check_straight_order2`; `src/apeGmsh/units.py::unit_spec`;
  `src/apeGmsh/opensees/_internal/build/fork_guards.py::fork_guard_lines`;
  `src/apeGmsh/opensees/_internal/build/validators/loads.py::UnconsumedModelDefinitionWarning`;
  `src/apeGmsh/opensees/material/nd/_soil.py::DruckerPrager`;
  `src/apeGmsh/results/readers/_buckets.py::canonical_node_component`; `apeGmshViewer/src/reader/ladruno.ts` (`KIND_MAP`);
  `apeGmshViewer/src/main/pairing.ts` (`SUFFIXES`, `classify`); `tests/freeze_census.py`; `tests/opensees/warrant_rows.py`;
  `scripts/land_pr.py::check_fork_pin`; `FORK_PIN`.
- ADRs [0114](0114-the-archive-is-the-program.md), [0121](0121-charter-v2-b-with-amendments.md),
  [0122](0122-ladruno-canonical-results-format.md), [0131](0131-all-in-ladruno.md), [0134](0134-mpm-particles.md),
  [0136](0136-adaptive-mesh-convergence.md), [0146](0146-aem-model-side.md) and ADR 0133 (`fem_hash` pairing).
