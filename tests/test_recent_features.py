"""
Resolver-level tests for recently-added features that shipped without
unit coverage:

* ``face_load``  (LoadResolver.resolve_face_load)
* ``face_sp``    (LoadResolver.resolve_face_sp)
* ``tied_contact`` (ConstraintResolver.resolve_tied_contact)
* ``node_to_surface_spring`` (ConstraintResolver.resolve_node_to_surface_spring)

All tests are resolver-level: synthetic node tags + coordinates, no
Gmsh session required.  They exercise the mathematical guarantees each
resolver must satisfy (force/moment equilibrium, rigid-body kinematics
at a centroid, kind-tag routing for the spring variant, …) rather than
implementation details.
"""
from __future__ import annotations

import contextlib
import io
import re
import unittest
from pathlib import Path

import numpy as np

from apeGmsh import apeGmsh
from apeGmsh.core.constraints import (
    NodeToSurfaceSpringDef,
    TiedContactDef,
)
from apeGmsh._kernel.resolvers._constraint_resolver import ConstraintResolver
from apeGmsh._kernel.records import (
    NodePairRecord,
    NodeToSurfaceRecord,
    SurfaceCouplingRecord,
)
from apeGmsh.core.loads import FaceLoadDef, FaceSPDef
from apeGmsh._kernel.resolvers._load_resolver import LoadResolver
from apeGmsh._kernel.records import ConstraintKind, NodalLoadRecord, SPRecord


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def _load_resolver(coords_by_tag):
    tags = np.array(sorted(coords_by_tag), dtype=np.int64)
    coords = np.array([coords_by_tag[int(t)] for t in tags], dtype=float)
    return LoadResolver(tags, coords)


def _constraint_resolver(coords_by_tag):
    tags = np.array(sorted(coords_by_tag), dtype=int)
    coords = np.array([coords_by_tag[int(t)] for t in tags], dtype=float)
    return ConstraintResolver(tags, coords)


def _face_of_four(side: float = 1.0, z: float = 0.0):
    """Unit square in the xy-plane with corner node tags 1..4."""
    return {
        1: (0.0,   0.0,   z),
        2: (side,  0.0,   z),
        3: (side,  side,  z),
        4: (0.0,   side,  z),
    }


# =====================================================================
# resolve_face_load
# =====================================================================

class TestResolveFaceLoad(unittest.TestCase):

    def test_pure_force_equal_split(self):
        """Force F on a 4-node face -> F/4 on each node, no moment."""
        r = _load_resolver(_face_of_four())
        defn = FaceLoadDef(
            target="face",
            force_xyz=(40.0, -20.0, 8.0),
        )
        records = r.resolve_face_load(defn, face_node_ids=[1, 2, 3, 4])
        self.assertEqual(len(records), 4)

        per_node = (10.0, -5.0, 2.0)
        for rec in records:
            self.assertIsInstance(rec, NodalLoadRecord)
            self.assertIsNone(rec.moment_xyz)
            for i in range(3):
                self.assertAlmostEqual(rec.force_xyz[i], per_node[i], places=10)

    def test_pure_moment_satisfies_equilibrium(self):
        """Moment M on a face -> nodal forces with Σf=0 and Σr×f=M."""
        coords = _face_of_four(side=2.0)
        r = _load_resolver(coords)
        M = np.array([0.0, 0.0, 15.0])   # pure z-moment
        defn = FaceLoadDef(target="face", moment_xyz=tuple(M))
        records = r.resolve_face_load(defn, face_node_ids=[1, 2, 3, 4])

        centroid = np.mean(list(coords.values()), axis=0)
        total_f = np.zeros(3)
        total_m = np.zeros(3)
        for rec in records:
            f = np.asarray(rec.force_xyz, dtype=float)
            xi = np.asarray(coords[rec.node_id], dtype=float)
            r_arm = xi - centroid
            total_f += f
            total_m += np.cross(r_arm, f)

        np.testing.assert_allclose(total_f, 0.0, atol=1e-10)
        np.testing.assert_allclose(total_m, M, atol=1e-10)

    def test_combined_force_and_moment_is_linear_superposition(self):
        coords = _face_of_four()
        r = _load_resolver(coords)
        F = (3.0, 0.0, -6.0)
        M = (0.0, 2.5, 0.0)

        recs_F = r.resolve_face_load(
            FaceLoadDef(target="f", force_xyz=F),
            face_node_ids=[1, 2, 3, 4],
        )
        recs_M = r.resolve_face_load(
            FaceLoadDef(target="f", moment_xyz=M),
            face_node_ids=[1, 2, 3, 4],
        )
        recs_FM = r.resolve_face_load(
            FaceLoadDef(target="f", force_xyz=F, moment_xyz=M),
            face_node_ids=[1, 2, 3, 4],
        )

        def by_node(recs):
            out: dict[int, np.ndarray] = {}
            for rc in recs:
                v = np.zeros(3)
                if rc.force_xyz is not None:
                    v = np.asarray(rc.force_xyz, dtype=float)
                out[rc.node_id] = out.get(rc.node_id, np.zeros(3)) + v
            return out

        a, b, c = by_node(recs_F), by_node(recs_M), by_node(recs_FM)
        for nid in (1, 2, 3, 4):
            np.testing.assert_allclose(a[nid] + b[nid], c[nid], atol=1e-10)

    def test_empty_face_node_list_returns_empty(self):
        r = _load_resolver({1: (0, 0, 0)})
        recs = r.resolve_face_load(
            FaceLoadDef(target="empty", force_xyz=(1, 0, 0)),
            face_node_ids=[],
        )
        self.assertEqual(recs, [])

    def test_magnitude_normal_acts_along_avg_normal(self):
        """magnitude=F, normal=True -> total = +F * n_avg, equal split.

        On a unit XY square (n_avg = +z) with F = 100, each of the 4
        nodes should receive (0, 0, +25).  Negative F gives the
        "into-face" (pressure-like) load.
        """
        coords = _face_of_four()
        r = _load_resolver(coords)
        defn = FaceLoadDef(
            target="f", magnitude=100.0, normal=True,
        )
        face = [1, 2, 3, 4]
        records = r.resolve_face_load(defn, face_node_ids=face, faces=[face])
        per_node_expected = (0.0, 0.0, +25.0)
        for rec in records:
            for i in range(3):
                self.assertAlmostEqual(
                    rec.force_xyz[i], per_node_expected[i], places=10,
                )

    def test_magnitude_direction_distributes_along_vector(self):
        """magnitude=F, direction=(...) -> total = F * d_unit, equal split."""
        r = _load_resolver(_face_of_four())
        defn = FaceLoadDef(
            target="f", magnitude=80.0, direction=(0.0, 3.0, 4.0),
        )
        records = r.resolve_face_load(defn, face_node_ids=[1, 2, 3, 4])
        # |d| = 5; per-node = 80 * (0, 0.6, 0.8) / 4 = (0, 12, 16)
        per_node_expected = (0.0, 12.0, 16.0)
        for rec in records:
            for i in range(3):
                self.assertAlmostEqual(
                    rec.force_xyz[i], per_node_expected[i], places=10,
                )

    def test_magnitude_normal_with_moment_compose(self):
        """magnitude/normal and moment_xyz contributions superpose."""
        coords = _face_of_four(side=2.0)
        r = _load_resolver(coords)
        face = [1, 2, 3, 4]

        recs_F = r.resolve_face_load(
            FaceLoadDef(target="f", magnitude=40.0, normal=True),
            face_node_ids=face, faces=[face],
        )
        recs_M = r.resolve_face_load(
            FaceLoadDef(target="f", moment_xyz=(0.0, 0.0, 9.0)),
            face_node_ids=face,
        )
        recs_FM = r.resolve_face_load(
            FaceLoadDef(
                target="f", magnitude=40.0, normal=True,
                moment_xyz=(0.0, 0.0, 9.0),
            ),
            face_node_ids=face, faces=[face],
        )

        def by_node(recs):
            out: dict[int, np.ndarray] = {}
            for rc in recs:
                v = (np.asarray(rc.force_xyz, dtype=float)
                     if rc.force_xyz is not None else np.zeros(3))
                out[rc.node_id] = out.get(rc.node_id, np.zeros(3)) + v
            return out

        a, b, c = by_node(recs_F), by_node(recs_M), by_node(recs_FM)
        for nid in face:
            np.testing.assert_allclose(a[nid] + b[nid], c[nid], atol=1e-10)

    def test_magnitude_normal_requires_faces(self):
        """normal=True without face geometry raises."""
        r = _load_resolver(_face_of_four())
        defn = FaceLoadDef(target="f", magnitude=100.0, normal=True)
        with self.assertRaises(ValueError):
            r.resolve_face_load(defn, face_node_ids=[1, 2, 3, 4], faces=None)

    def test_magnitude_without_normal_or_direction_raises(self):
        r = _load_resolver(_face_of_four())
        defn = FaceLoadDef(target="f", magnitude=100.0)
        with self.assertRaises(ValueError):
            r.resolve_face_load(defn, face_node_ids=[1, 2, 3, 4])


# =====================================================================
# resolve_face_sp
# =====================================================================

class TestResolveFaceSP(unittest.TestCase):

    def test_pure_translation_assigns_uniform_displacement(self):
        """Pure disp at centroid -> same (ux, uy, uz) on every node."""
        r = _load_resolver(_face_of_four())
        defn = FaceSPDef(
            target="face",
            dofs=[1, 1, 1],
            disp_xyz=(0.3, -0.1, 2.0),
        )
        recs = r.resolve_face_sp(defn, face_node_ids=[1, 2, 3, 4])
        self.assertEqual(len(recs), 4 * 3)  # 4 nodes × 3 dofs

        by_node: dict[int, dict[int, float]] = {}
        for rc in recs:
            self.assertIsInstance(rc, SPRecord)
            by_node.setdefault(rc.node_id, {})[rc.dof] = rc.value

        for nid in (1, 2, 3, 4):
            self.assertAlmostEqual(by_node[nid][1],  0.3, places=10)
            self.assertAlmostEqual(by_node[nid][2], -0.1, places=10)
            self.assertAlmostEqual(by_node[nid][3],  2.0, places=10)

    def test_pure_rotation_about_z_gives_tangential_disp(self):
        """θz about centroid -> ux_i = -θz·ry, uy_i = +θz·rx."""
        coords = _face_of_four(side=2.0)
        r = _load_resolver(coords)
        theta_z = 0.5
        defn = FaceSPDef(
            target="face",
            dofs=[1, 1, 1],
            rot_xyz=(0.0, 0.0, theta_z),
        )
        recs = r.resolve_face_sp(defn, face_node_ids=[1, 2, 3, 4])

        centroid = np.mean(list(coords.values()), axis=0)
        by_node: dict[int, dict[int, float]] = {}
        for rc in recs:
            by_node.setdefault(rc.node_id, {})[rc.dof] = rc.value

        for nid in (1, 2, 3, 4):
            r_arm = np.asarray(coords[nid], dtype=float) - centroid
            expected_ux = -theta_z * r_arm[1]
            expected_uy =  theta_z * r_arm[0]
            self.assertAlmostEqual(by_node[nid][1], expected_ux, places=10)
            self.assertAlmostEqual(by_node[nid][2], expected_uy, places=10)
            self.assertAlmostEqual(by_node[nid][3], 0.0, places=10)

    def test_dof_mask_skips_free_directions(self):
        """A mask of [1, 0, 1] should emit only DOFs 1 and 3 per node."""
        r = _load_resolver(_face_of_four())
        defn = FaceSPDef(
            target="f",
            dofs=[1, 0, 1],
            disp_xyz=(1.0, 99.0, 2.0),   # 99.0 should never appear
        )
        recs = r.resolve_face_sp(defn, face_node_ids=[1, 2, 3, 4])
        dofs_seen = sorted({rc.dof for rc in recs})
        self.assertEqual(dofs_seen, [1, 3])
        self.assertEqual(len(recs), 4 * 2)
        for rc in recs:
            self.assertNotEqual(rc.value, 99.0)

    def test_homogeneous_fix_flags_is_homogeneous_true(self):
        """disp=None and rot=None -> every SPRecord has value=0 and
        is_homogeneous=True."""
        r = _load_resolver(_face_of_four())
        defn = FaceSPDef(target="f", dofs=[1, 1, 1])
        recs = r.resolve_face_sp(defn, face_node_ids=[1, 2, 3, 4])
        self.assertEqual(len(recs), 12)
        for rc in recs:
            self.assertEqual(rc.value, 0.0)
            self.assertTrue(rc.is_homogeneous)

    def test_magnitude_normal_translates_along_avg_normal(self):
        """magnitude=u, normal=True -> uniform u * n_avg on all nodes."""
        coords = _face_of_four()
        r = _load_resolver(coords)
        face = [1, 2, 3, 4]
        defn = FaceSPDef(
            target="f", dofs=[1, 1, 1],
            magnitude=0.05, normal=True,
        )
        recs = r.resolve_face_sp(defn, face_node_ids=face, faces=[face])
        # n_avg = +z, magnitude=0.05 -> u_i = (0, 0, 0.05) for every node
        by_node: dict[int, dict[int, float]] = {}
        for rc in recs:
            by_node.setdefault(rc.node_id, {})[rc.dof] = rc.value
        for nid in face:
            self.assertAlmostEqual(by_node[nid][1], 0.0,  places=10)
            self.assertAlmostEqual(by_node[nid][2], 0.0,  places=10)
            self.assertAlmostEqual(by_node[nid][3], 0.05, places=10)

    def test_magnitude_direction_translates_along_vector(self):
        r = _load_resolver(_face_of_four())
        defn = FaceSPDef(
            target="f", dofs=[1, 1, 1],
            magnitude=10.0, direction=(0.0, 3.0, 4.0),
        )
        recs = r.resolve_face_sp(defn, face_node_ids=[1, 2, 3, 4])
        # |d|=5; u_i = 10 * (0, 0.6, 0.8) = (0, 6, 8)
        by_node: dict[int, dict[int, float]] = {}
        for rc in recs:
            by_node.setdefault(rc.node_id, {})[rc.dof] = rc.value
        for nid in (1, 2, 3, 4):
            self.assertAlmostEqual(by_node[nid][1], 0.0, places=10)
            self.assertAlmostEqual(by_node[nid][2], 6.0, places=10)
            self.assertAlmostEqual(by_node[nid][3], 8.0, places=10)

    def test_magnitude_normal_with_rotation_compose(self):
        """magnitude/normal and rot_xyz contributions superpose."""
        coords = _face_of_four(side=2.0)
        r = _load_resolver(coords)
        face = [1, 2, 3, 4]

        recs_T = r.resolve_face_sp(
            FaceSPDef(target="f", dofs=[1, 1, 1],
                      magnitude=0.1, normal=True),
            face_node_ids=face, faces=[face],
        )
        recs_R = r.resolve_face_sp(
            FaceSPDef(target="f", dofs=[1, 1, 1],
                      rot_xyz=(0.0, 0.0, 0.5)),
            face_node_ids=face,
        )
        recs_TR = r.resolve_face_sp(
            FaceSPDef(target="f", dofs=[1, 1, 1],
                      magnitude=0.1, normal=True,
                      rot_xyz=(0.0, 0.0, 0.5)),
            face_node_ids=face, faces=[face],
        )

        def by_node(recs):
            out: dict[tuple[int, int], float] = {}
            for rc in recs:
                out[(rc.node_id, rc.dof)] = rc.value
            return out

        a, b, c = by_node(recs_T), by_node(recs_R), by_node(recs_TR)
        for nid in face:
            for dof in (1, 2, 3):
                self.assertAlmostEqual(
                    a[(nid, dof)] + b[(nid, dof)],
                    c[(nid, dof)], places=10,
                )

    def test_magnitude_normal_requires_faces(self):
        r = _load_resolver(_face_of_four())
        defn = FaceSPDef(
            target="f", dofs=[1, 1, 1],
            magnitude=0.1, normal=True,
        )
        with self.assertRaises(ValueError):
            r.resolve_face_sp(
                defn, face_node_ids=[1, 2, 3, 4], faces=None,
            )


# =====================================================================
# resolve_tied_contact
# =====================================================================

class TestResolveTiedContact(unittest.TestCase):

    def test_one_directional_slave_to_master_only(self):
        """Tied contact is one-directional (PR-E / D8): the slave
        surface conforms to the master.  The old bidirectional
        concatenation produced cyclic/over-determined MPCs (a node
        both slave and master) — 8 records here; the correct
        behaviour is 4 (slaves 11..14 → master face) and NO master
        node ever appears as a slave_node."""
        coords = {
            1:  (0.0, 0.0, 0.0),
            2:  (1.0, 0.0, 0.0),
            3:  (1.0, 1.0, 0.0),
            4:  (0.0, 1.0, 0.0),
            11: (0.0, 0.0, 0.0),
            12: (1.0, 0.0, 0.0),
            13: (1.0, 1.0, 0.0),
            14: (0.0, 1.0, 0.0),
        }
        r = _constraint_resolver(coords)
        master_face = np.array([[1, 2, 3, 4]], dtype=int)
        slave_face  = np.array([[11, 12, 13, 14]], dtype=int)
        defn = TiedContactDef(
            master_label="A",
            slave_label="B",
            tolerance=0.1,
        )
        rec = r.resolve_tied_contact(
            defn,
            master_face, slave_face,
            master_nodes={1, 2, 3, 4},
            slave_nodes={11, 12, 13, 14},
        )
        self.assertIsInstance(rec, SurfaceCouplingRecord)
        self.assertEqual(rec.kind, ConstraintKind.TIED_CONTACT)
        # One-directional: 4 slave→master records only.
        self.assertEqual(len(rec.slave_records), 4)
        slave_sn = {ir.slave_node for ir in rec.slave_records}
        self.assertEqual(slave_sn, {11, 12, 13, 14})
        # No master node is tied as a slave → no cyclic MPC.
        self.assertEqual(slave_sn & {1, 2, 3, 4}, set())
        for ir in rec.slave_records:
            self.assertAlmostEqual(float(np.sum(ir.weights)), 1.0, places=8)

    def test_tolerance_excludes_distant_faces(self):
        """Slave face offset in z > tolerance -> fail loud.

        Silent-failures slice 2: an interface where EVERY slave node
        fails the projection tolerance used to resolve to an empty
        record list — a tie that bonds nothing while the model still
        solves.  The shared ``resolve_tie`` choke point now raises."""
        coords = {
            1: (0.0, 0.0, 0.0),  2: (1.0, 0.0, 0.0),
            3: (1.0, 1.0, 0.0),  4: (0.0, 1.0, 0.0),
            11: (0.0, 0.0, 5.0), 12: (1.0, 0.0, 5.0),
            13: (1.0, 1.0, 5.0), 14: (0.0, 1.0, 5.0),
        }
        r = _constraint_resolver(coords)
        with self.assertRaisesRegex(ValueError, "resolved 0 records"):
            r.resolve_tied_contact(
                TiedContactDef(master_label="A", slave_label="B",
                               tolerance=0.5),
                np.array([[1, 2, 3, 4]], dtype=int),
                np.array([[11, 12, 13, 14]], dtype=int),
                master_nodes={1, 2, 3, 4},
                slave_nodes={11, 12, 13, 14},
            )


# =====================================================================
# resolve_node_to_surface_spring
# =====================================================================

class TestResolveNodeToSurfaceSpring(unittest.TestCase):

    def test_rigid_link_records_tagged_as_stiff(self):
        """The spring variant must tag master->phantom links with
        RIGID_BEAM_STIFF so stiff_beam_groups() picks them up and
        rigid_link_groups() skips them."""
        coords = {
            1: (0.0, 0.0, 0.5),   # master above the face
            2: (0.0, 0.0, 0.0),
            3: (1.0, 0.0, 0.0),
            4: (1.0, 1.0, 0.0),
            5: (0.0, 1.0, 0.0),
        }
        r = _constraint_resolver(coords)
        defn = NodeToSurfaceSpringDef(master_label="1", slave_label="face")
        rec = r.resolve_node_to_surface_spring(
            defn, master_tag=1, slave_nodes={2, 3, 4, 5},
        )
        self.assertIsInstance(rec, NodeToSurfaceRecord)
        self.assertEqual(rec.kind, ConstraintKind.NODE_TO_SURFACE_SPRING)

        self.assertEqual(len(rec.rigid_link_records), 4)
        for pair in rec.rigid_link_records:
            self.assertIsInstance(pair, NodePairRecord)
            self.assertEqual(pair.kind, ConstraintKind.RIGID_BEAM_STIFF)

        self.assertEqual(len(rec.equal_dof_records), 4)
        for pair in rec.equal_dof_records:
            self.assertEqual(pair.kind, ConstraintKind.EQUAL_DOF)
            self.assertEqual(pair.dofs, [1, 2, 3])

    def test_phantom_tags_are_contiguous_and_above_existing(self):
        """Phantom node tags must be contiguous and start above the
        highest existing node tag so solvers can ops.node() them."""
        coords = {
            1:  (0.0, 0.0, 0.0),
            10: (1.0, 0.0, 0.0),
            20: (1.0, 1.0, 0.0),
            30: (0.0, 1.0, 0.0),
            42: (0.0, 0.0, 1.0),  # master
        }
        r = _constraint_resolver(coords)
        defn = NodeToSurfaceSpringDef(master_label="42", slave_label="face")
        rec = r.resolve_node_to_surface_spring(
            defn, master_tag=42, slave_nodes={1, 10, 20, 30},
        )
        # Existing max tag = 42 -> phantoms must start at 43
        self.assertEqual(len(rec.phantom_nodes), 4)
        self.assertEqual(min(rec.phantom_nodes), 43)
        self.assertEqual(max(rec.phantom_nodes), 46)
        # Contiguous
        self.assertEqual(
            rec.phantom_nodes,
            list(range(min(rec.phantom_nodes),
                       min(rec.phantom_nodes) + len(rec.phantom_nodes))),
        )

    def test_offsets_are_slave_coords_minus_master(self):
        """Each rigid link's offset must equal (slave_xyz - master_xyz)."""
        coords = {
            1: (2.0, 3.0, 5.0),   # master
            2: (2.0, 3.0, 0.0),
            3: (7.0, 3.0, 0.0),
        }
        r = _constraint_resolver(coords)
        defn = NodeToSurfaceSpringDef(master_label="1", slave_label="face")
        rec = r.resolve_node_to_surface_spring(
            defn, master_tag=1, slave_nodes={2, 3},
        )
        master_xyz = np.asarray(coords[1])
        for pair in rec.rigid_link_records:
            # phantom was created from a slave; find which slave via
            # the corresponding equal_dof record (phantom -> slave)
            edof = next(e for e in rec.equal_dof_records
                        if e.master_node == pair.slave_node)
            slave_xyz = np.asarray(coords[edof.slave_node])
            expected = slave_xyz - master_xyz
            np.testing.assert_allclose(pair.offset, expected, atol=1e-12)


class TestPagesNameCallsThatExist(unittest.TestCase):
    """The pages that replaced the retired names (#3506) call real things."""

    ROOT = Path(__file__).resolve().parents[1]

    def _guide(self):
        return (self.ROOT / "docs" / "migration.md").read_text(encoding="utf-8")

    def _blocks(self):
        return re.findall(r"```python\n(.*?)```", self._guide(), re.S)

    def _transform(self):
        script = next(b for b in self._blocks() if "def transform(" in b)
        namespace: dict = {}
        exec(script.split("SKIP = ")[0], namespace)
        return namespace["transform"]

    def test_codemod_output_of_the_old_example_runs(self):
        old = next(b for b in self._blocks() if "from pyGmsh import pyGmsh" in b)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(self._transform()(old), {})
        self.assertIn("total mass: 2400 kg", out.getvalue())

    def test_guide_warns_of_the_box_filter_the_codemod_leaves(self):
        old = 'g.mesh_selection.filter_set(0, src, name="top", in_box=box)'
        self.assertEqual(self._transform()(old), old)
        with apeGmsh(model_name="boxdefault", verbose=False) as g:
            vol = g.model.geometry.add_box(0, 0, 0, 1, 1, 1)
            g.physical.add_volume([vol], name="body")
            g.mesh.sizing.set_global_size(0.5)
            g.mesh.generation.generate(3)
            src = g.mesh_selection.from_physical(3, "body")
            names = {"g": g, "src": src, "box": (0, 0, 0, 1, 1, 1)}
            every = len(g.mesh_selection.get_nodes(0, src)["tags"])
            silent = eval(old, names)
            fixed = eval(old[:-1] + ", inclusive=True)", names)
            # it still runs, and loses the upper faces without a word
            self.assertLess(len(g.mesh_selection.get_nodes(0, silent)["tags"]), every)
            self.assertEqual(len(g.mesh_selection.get_nodes(0, fixed)["tags"]), every)
        lead = self._guide().split("For a mechanical find-replace")[1]
        lead = lead.split("```python")[0]
        self.assertIn("filter_set(..., in_box=...)", lead)
        self.assertIn("inclusive=True", lead)

    def test_codemod_renames_a_group_passed_by_keyword(self):
        transform = self._transform()
        calls = [
            'set_algorithm_by_physical(name="W", algorithm="quads")',
            'set_transfinite_by_physical(name="W", dim=2)',
            'set_recombine_by_physical(name="W")',
            'set_smoothing_by_physical(name="W", val=3)',
        ]
        with apeGmsh(model_name="codemod", verbose=False) as g:
            face = g.model.geometry.add_rectangle(0, 0, 0, 1, 1)
            g.physical.add_surface([face], name="W")
            for call in calls:
                with self.subTest(call=call):
                    exec(transform(f"g.mesh.{call}"), {"g": g})

    def test_import_lines_the_guide_adds_resolve(self):
        lines = re.findall(r"^\+(from \S+ import .+)$", self._guide(), re.M)
        self.assertIn("from apeGmsh import apeGmsh", lines)
        for line in lines:
            with self.subTest(line=line):
                exec(line, {})

    def test_names_listed_as_staying_on_model_exist(self):
        section = self._guide().split("### What stays on `Model` directly")[1]
        names = re.findall(r"^- `g\.model\.(\w+)\(", section.split("\n## ")[0], re.M)
        self.assertIn("sync", names)
        with apeGmsh(model_name="stays", verbose=False) as g:
            for name in names:
                with self.subTest(name=name):
                    self.assertTrue(callable(getattr(g.model, name)))

    def test_skill_constraint_signatures_are_real_verbs(self):
        text = (
            self.ROOT / "skills" / "apegmsh" / "references" / "api-cheatsheet.md"
        ).read_text(encoding="utf-8")
        section = text.split("## `g.constraints`")[1]
        block = section.split("\n```")[1]
        names = re.findall(r"^(\w+)\(", block, re.M)
        self.assertIn("contact", names)
        with apeGmsh(model_name="skill", verbose=False) as g:
            missing = [n for n in names if not hasattr(g.constraints, n)]
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
