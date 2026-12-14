"""Per-element out-of-plane stress/strain recovery from the model broker.

For 2-D continuum results only the three in-plane tensor components are
stored. The physically-correct out-of-plane component depends on the
element's plane idealization, which OpenSees records:

* **Plane stress** element → σ_zz = 0 exactly (any material); the
  conjugate ε_zz = -ν/(1-ν)(ε_xx+ε_yy).
* **Plane strain** element → ε_zz = 0 exactly; the conjugate
  σ_zz = ν(σ_xx+σ_yy) (exact for linear elasticity — for a nonlinear
  material the true σ_zz is the material's internal σ33, which stock
  OpenSees does not record, so this is an elastic estimate).

This module reads each element's plane type + Poisson's ratio from the
``OpenSeesModel`` broker (``model.elements()`` / ``model.materials()``)
and synthesizes the missing ``*_zz`` column *per element*, so a model
that mixes plane-stress and plane-strain elements is handled correctly.
The result is injected into the columns dict the derived-scalar layer
already consumes — so if a file ever *does* store ``stress_zz`` (e.g. a
fork that records the material's σ33), that real value is used and this
reconstruction is skipped.

Everything here is best-effort and defensive: any element/material it
cannot parse contributes no recovery (that element falls back to a zero
out-of-plane component, i.e. plane stress for σ / plane strain for ε).
That fallback is *reported*, not silent — an unrecoverable element
raises :class:`OutOfPlaneRecoveryWarning` at read time, because a
wrong-but-confident σ_zz corrupts every invariant built on it.
"""
from __future__ import annotations

import warnings
import weakref
from typing import Any, Optional

import numpy as np

# Materials whose Poisson's ratio is a direct positional param.
_NU_AT_PARAM1 = frozenset({
    "ElasticIsotropic",
    "ElasticIsotropicPlaneStrain2D",
    "ElasticIsotropicPlaneStress2D",
    "ASDConcrete3D",
})
# Materials parameterised by (K, G) at params[0], params[1].
_KG_MATERIALS = frozenset({
    "J2Plasticity", "DruckerPrager", "LadrunoJ2", "LadrunoJ2Finite",
})
# 2-D elements whose args are [thickness, plane_type, mat_tag, ...] after
# the connectivity prefix is stripped on a from_h5 load.
_POSITIONAL_PLANE_ELEMENTS = frozenset({
    "quad", "tri31", "tri6n", "BezierTri6",
})
# 2-D Ladruno elements: args are [mat_tag, ...flags]; plane_type is the
# value after a "-type" flag (absent → the "PlaneStrain" default).
_FLAG_PLANE_ELEMENTS = frozenset({
    "LadrunoQuad", "LadrunoCST", "LadrunoLST",
})
# LadrunoUP is one token spanning 2-D and 3-D shapes; in 2-D it is plane
# strain by construction (no -type flag exists). Its only dimensional
# witness in the arg tail is the per-axis permeability count.
_UP_PLANE_ELEMENT = "LadrunoUP"

_CACHE: dict[object, dict[int, tuple[Optional[str], Optional[float]]]] = {}
# Warning dedupe: inject_out_of_plane runs per frame in the viewer, so a
# raw warnings.warn would fire once per redraw.
_WARNED: set[tuple] = set()
# Models keyed by identity (no model_hash): one weakref.finalize per live
# model, which purges the model's _CACHE and _WARNED entries when it is
# collected, so a later model handed the same id() starts clean. Nothing
# here holds the model itself.
_FINALIZERS: dict[tuple, weakref.finalize] = {}
# The key of a model that cannot be weakly referenced: no entry is filed
# under it, so its map is rebuilt and its warnings re-fire on every read.
_UNCACHED = ("uncached",)


class OutOfPlaneRecoveryWarning(UserWarning):
    """A 2-D element's out-of-plane component could not be recovered.

    Raised by :func:`inject_out_of_plane` when the model does not tell it
    an element's plane idealization (unknown ``type_token``) or its
    material's Poisson's ratio. The component is left at zero there, which
    silently corrupts every derived scalar built on the 3-D tensor
    (von Mises, principals, mean stress, triaxiality) — force the
    idealization with ``plane=`` / ``nu=`` on the read instead.
    """


def _cache_key(model: Any) -> tuple:
    """Cache key for a model's plane-recovery map and warning dedupe.

    The plane map depends on the ``/opensees`` zone (element plane types,
    material ν), not only on the mesh. ``snapshot_id`` hashes the mesh
    alone (``mesh/_femdata_hash.py``), so one mesh run as plane strain and
    then as plane stress shares it (#2923). The key therefore carries
    ``lineage.model_hash``, the content hash of the bridge zone chained
    to the mesh: two brokers over the same archive share one map, and two
    models on one mesh never do.

    A model with no ``model_hash`` (no lineage, ``None``, or the in-memory
    compose path where it is the ``snapshot_id`` itself) is keyed by
    ``id(model)``. On first sight one ``weakref.finalize`` is registered
    for it, which purges the key when the model is collected: the entry
    lives exactly as long as the model, and a later model handed the same
    ``id`` never sees it. O(1), and the module never holds the model.

    A model that cannot be weakly referenced gets :data:`_UNCACHED`:
    nothing is filed for it, so its map is rebuilt and its warnings fire
    on every read. Every broker apeGmsh builds (``OpenSeesModel``,
    ``FEMData``) is weakly referenceable.
    """
    sid = getattr(model, "snapshot_id", None) or ""
    lineage = getattr(model, "lineage", None)
    mhash = lineage.model_hash if lineage is not None else None
    if mhash and mhash != sid:
        return ("model_hash", sid, mhash)
    key = ("id", id(model))
    tracked = _FINALIZERS.get(key)
    if tracked is not None and tracked.alive:
        # A live finalizer under this id tracks a live object, and two
        # live objects never share an id: it is this model's.
        return key
    try:
        tracked = weakref.finalize(model, _purge, key)
    except TypeError:
        return _UNCACHED
    # First sight: nothing filed under this id can belong to this model.
    _purge(key)
    _FINALIZERS[key] = tracked
    return key


def _purge(key: tuple) -> None:
    """Drop every cache, warning and finalizer entry filed under ``key``.

    Also a ``weakref.finalize`` callback, so it can run at any garbage
    collection, including one an allocation triggers inside another
    ``_purge``. It iterates ``_WARNED.copy()``, never the live set:
    ``set.copy`` copies the table in C with no allocation that can start
    a collection mid-copy. ``tuple(_WARNED)`` is not that: on CPython
    3.10/3.11 it can grow its result mid-iteration, the collection that
    growth starts runs a finalizer that shrinks ``_WARNED``, and the copy
    raises ``RuntimeError: Set changed size during iteration`` (#2931).
    ``_CACHE`` and ``_FINALIZERS`` are only ever indexed, never iterated.
    """
    _CACHE.pop(key, None)
    _FINALIZERS.pop(key, None)
    _WARNED.difference_update([w for w in _WARNED.copy() if w[0] == key])


def _first_warning(situation: tuple) -> bool:
    """Whether a warning situation is new for its model, filing it if so.

    ``situation[0]`` is the model's :func:`_cache_key`. A model filed
    under :data:`_UNCACHED` has no identity to dedupe on, so every one of
    its situations is new.
    """
    if situation[0] is _UNCACHED:
        return True
    if situation in _WARNED:
        return False
    _WARNED.add(situation)
    return True


def _as_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_plane(text: Any) -> Optional[str]:
    s = str(text).lower()
    if "strain" in s:
        return "PlaneStrain"
    if "stress" in s:
        return "PlaneStress"
    return None


def _material_nu(rec: Any) -> Optional[float]:
    """Poisson's ratio for an nD material record, or ``None``."""
    token = getattr(rec, "type_token", "")
    params = tuple(getattr(rec, "params", ()) or ())
    try:
        if token in _NU_AT_PARAM1 and len(params) >= 2:
            return _as_float(params[1])
        if token in _KG_MATERIALS and len(params) >= 2:
            k, g = _as_float(params[0]), _as_float(params[1])
            if k is not None and g is not None and (3.0 * k + g) != 0.0:
                return (3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g))
        # ASDPlastic-family (MohrCoulomb, generic): scan for the token pair.
        for i, p in enumerate(params[:-1]):
            if isinstance(p, str) and p == "PoissonsRatio":
                return _as_float(params[i + 1])
    except Exception:
        return None
    return None


def _up_perm_dim(args: tuple) -> Optional[int]:
    """Spatial dimension a ``LadrunoUP`` record declares, or ``None``.

    The permeability flag (``-perm k1 k2 <k3>`` or its ``-permH`` sugar)
    carries one value per axis and is always emitted, so counting the
    numeric run after it is the record's dimensional witness.
    """
    for i, a in enumerate(args):
        if a in ("-perm", "-permH"):
            n = 0
            for v in args[i + 1:]:
                if isinstance(v, str):
                    break
                n += 1
            return n
    return None


def _element_plane_and_mat(rec: Any) -> tuple[Optional[str], Optional[int]]:
    """``(plane_type, mat_tag)`` for a 2-D element record, else ``(None, None)``."""
    token = getattr(rec, "type_token", "")
    args = tuple(getattr(rec, "args", ()) or ())
    try:
        if token in _POSITIONAL_PLANE_ELEMENTS and len(args) >= 3:
            return _normalize_plane(args[1]), int(args[2])
        if token in _FLAG_PLANE_ELEMENTS and len(args) >= 1:
            mat_tag = int(args[0])
            plane = "PlaneStrain"     # Ladruno default when no -type flag
            for i, a in enumerate(args[:-1]):
                if a == "-type":
                    plane = _normalize_plane(args[i + 1]) or plane
                    break
            return plane, mat_tag
        if token == _UP_PLANE_ELEMENT and len(args) >= 1:
            # 2-D u-p is plane strain by construction; a 3-D record is
            # left unclassified (its σ_zz is recorded, so it never
            # reaches this recovery anyway).
            if _up_perm_dim(args) == 2:
                return "PlaneStrain", int(args[0])
            return None, None
    except Exception:
        return None, None
    return None, None


def plane_recovery_map(
    model: Any,
) -> dict[int, tuple[Optional[str], Optional[float]]]:
    """``{fem_eid: (plane_type, nu)}`` for the model's 2-D elements.

    Cached per :func:`_cache_key` (the model's content, else the
    object). Empty when the model carries no parseable
    element/material records (e.g. a synthetic results file with no
    ``/opensees`` zone) — callers then fall back to a zero out-of-plane
    component.
    """
    key = _cache_key(model)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    out: dict[int, tuple[Optional[str], Optional[float]]] = {}
    try:
        nd_materials = model.materials(family="nd")
    except Exception:
        nd_materials = ()
    nu_by_tag: dict[int, float] = {}
    for rec in nd_materials or ():
        nu = _material_nu(rec)
        tag = getattr(rec, "tag", None)
        if nu is not None and tag is not None:
            nu_by_tag[int(tag)] = nu

    try:
        elements = model.elements()
    except Exception:
        elements = ()
    for rec in elements or ():
        plane, mat_tag = _element_plane_and_mat(rec)
        if plane is None:
            continue
        fem_eid = getattr(rec, "fem_eid", None)
        if fem_eid is None or int(fem_eid) < 0:
            continue
        nu = nu_by_tag.get(int(mat_tag)) if mat_tag is not None else None
        out[int(fem_eid)] = (plane, nu)

    if key is not _UNCACHED:
        _CACHE[key] = out
    return out


def _element_tokens(model: Any, fem_eids: np.ndarray) -> tuple[str, ...]:
    """Distinct ``type_token``s behind a set of fem element ids.

    Only walked on the warning path — naming the offending element type
    is what turns "your invariants are wrong" into an actionable report.
    """
    want = {int(e) for e in fem_eids}
    try:
        elements = model.elements()
    except Exception:
        return ()
    toks: set[str] = set()
    for rec in elements or ():
        fem_eid = getattr(rec, "fem_eid", None)
        if fem_eid is not None and int(fem_eid) in want:
            toks.add(str(getattr(rec, "type_token", "") or "?"))
    return tuple(sorted(toks))


def _warn_unrecovered(
    model: Any, uniq: np.ndarray, code_u: np.ndarray, nu_u: np.ndarray,
    *, prefix: str,
) -> None:
    """Warn about elements whose out-of-plane component stays a wrong zero.

    Two failure modes, both of which leave ``{prefix}_zz`` at 0:

    * the element's plane idealization is unknown (its ``type_token`` is
      not one this module parses, or the model carries no records at all);
    * it *is* the idealization whose fill needs ν, but the material's
      Poisson's ratio could not be read.

    An element correctly recovered as zero (plane stress for σ, plane
    strain for ε) is not reported — that zero is exact.
    """
    # The code whose nonzero fill needs ν: plane strain (1) for stress,
    # plane stress (2) for strain.
    needs_nu = 1 if prefix == "stress" else 2
    unknown = code_u == 0
    no_nu = (code_u == needs_nu) & ~np.isfinite(nu_u)
    n_unknown, n_no_nu = int(unknown.sum()), int(no_nu.sum())
    if not (n_unknown or n_no_nu):
        return

    tokens = _element_tokens(model, uniq[unknown]) if n_unknown else ()
    key = (_cache_key(model), prefix, n_unknown, n_no_nu, tokens)
    if not _first_warning(key):
        return

    zz = f"{prefix}_zz"
    parts: list[str] = []
    if n_unknown:
        named = f" (type_token: {', '.join(tokens)})" if tokens else ""
        parts.append(
            f"{n_unknown} of {uniq.size} element(s) could not be classified "
            f"as plane stress / plane strain{named}"
        )
    if n_no_nu:
        parts.append(
            f"{n_no_nu} element(s) need Poisson's ratio, which could not be "
            f"read from their material"
        )
    warnings.warn(
        f"Out-of-plane {zz} recovery is incomplete: " + "; ".join(parts)
        + f". {zz} is left at 0 there, so every derived scalar built on the "
        f"3-D tensor (von Mises, principal stresses, mean stress) is wrong "
        f"for those elements. Force the idealization explicitly with "
        f"plane='strain' (or 'stress') + nu=... on the read — "
        f"results.elements.gauss.get(...), ContourStyle, "
        f"PrincipalGlyphStyle, results.plot.contour(...).",
        OutOfPlaneRecoveryWarning, stacklevel=3,
    )


def _warn_nan_recorded(
    model: Any, stored_zz: np.ndarray, *, prefix: str,
) -> None:
    """Warn that a *recorded* ``{prefix}_zz`` column carries NaN entries.

    Distinct from :func:`_warn_unrecovered`, which reports a model this
    module cannot parse.  Here the model parses fine and the element DID
    report the out-of-plane component — the material simply does not
    expose it (``NDMaterial::getStressZZ`` returns ``quiet_NaN`` unless the
    material overrides it), so those samples silently fall back to the
    ν-estimate.  Naming that cause is what tells the user to change the
    material rather than to force ``plane=`` / ``nu=`` on the read.
    """
    n_nan = int((~np.isfinite(stored_zz)).sum())
    key = (_cache_key(model), prefix, "nan_recorded", n_nan)
    if not _first_warning(key):
        return

    zz = f"{prefix}_zz"
    warnings.warn(
        f"Recorded {zz} is NaN at {n_nan} of {stored_zz.size} sample(s): the "
        f"element reported the out-of-plane component but its material does "
        f"not expose it (OpenSees NDMaterial::getStressZZ returns NaN unless "
        f"the material overrides it). Those samples fall back to the elastic "
        f"estimate, which is exact only while the material is elastic: at "
        f"plastic integration points it can be wrong by tens of percent, and "
        f"every derived scalar built on the 3-D tensor (von Mises, principal "
        f"stresses, mean stress) inherits that error. Use a material that "
        f"exposes the out-of-plane component if you need it there.",
        OutOfPlaneRecoveryWarning, stacklevel=3,
    )


def inject_out_of_plane(
    columns: dict[str, np.ndarray], element_index: np.ndarray, *,
    prefix: str, model: Any,
) -> bool:
    """Synthesize the per-element ``{prefix}_zz`` column from the model.

    Mutates ``columns`` in place, adding ``stress_zz`` / ``strain_zz``
    computed per element from its plane type + ν. No-op (returns
    ``False``) when the ``_zz`` column already exists (3-D data or a
    fork that recorded it), the in-plane columns are missing, or the
    model resolves no 2-D element — the caller then leaves the
    out-of-plane component at zero. Returns ``True`` if a column was
    injected.

    Any element left with a possibly-wrong zero raises
    :class:`OutOfPlaneRecoveryWarning` (once per distinct situation).
    """
    zz_key = f"{prefix}_zz"
    stored_zz = columns.get(zz_key)
    if stored_zz is not None:
        stored_zz = np.asarray(stored_zz, dtype=np.float64)
        if np.isfinite(stored_zz).all():
            return False      # fully recorded real σ_zz → use verbatim
        # else: partially recorded (NaN sentinel where the material could
        # not supply it) — fall through and fill only the NaN entries.
        _warn_nan_recorded(model, stored_zz, prefix=prefix)
    xx = columns.get(f"{prefix}_xx")
    yy = columns.get(f"{prefix}_yy")
    if xx is None or yy is None:
        return False
    pmap = plane_recovery_map(model)

    eidx = np.asarray(element_index, dtype=np.int64)
    uniq, inv = np.unique(eidx, return_inverse=True)
    # Per-unique-element: code (1=plane strain, 2=plane stress, 0=other) + ν.
    code_u = np.zeros(uniq.size, dtype=np.int8)
    nu_u = np.full(uniq.size, np.nan, dtype=np.float64)
    for i, e in enumerate(uniq):
        plane, nu = pmap.get(int(e), (None, None))
        if plane == "PlaneStrain":
            code_u[i] = 1
        elif plane == "PlaneStress":
            code_u[i] = 2
        if nu is not None:
            nu_u[i] = nu
    # Report before the empty-map bail-out: a model whose 2-D elements are
    # ALL unclassifiable is exactly the case worth warning about.
    _warn_unrecovered(model, uniq, code_u, nu_u, prefix=prefix)
    if not pmap:
        return False
    code_gp = code_u[inv]          # (N,)
    nu_gp = nu_u[inv]              # (N,)
    has_nu = np.isfinite(nu_gp)

    in_plane_sum = np.asarray(xx, dtype=np.float64) + np.asarray(yy, dtype=np.float64)
    if prefix == "stress":
        # Plane strain: σ_zz = ν(σ_xx+σ_yy). Plane stress / other: 0.
        factor = np.where((code_gp == 1) & has_nu, nu_gp, 0.0)
        zz = factor * in_plane_sum
    else:  # strain
        # Plane stress: ε_zz = -ν/(1-ν)(ε_xx+ε_yy). Plane strain / other: 0.
        safe = has_nu & (nu_gp != 1.0)
        coef = np.where((code_gp == 2) & safe, -nu_gp / (1.0 - nu_gp), 0.0)
        zz = coef * in_plane_sum

    if stored_zz is not None:
        # Keep the recorded (finite) σ_zz; fill only the NaN sentinels.
        columns[zz_key] = np.where(np.isfinite(stored_zz), stored_zz, zz)
    else:
        columns[zz_key] = zz
    return True
