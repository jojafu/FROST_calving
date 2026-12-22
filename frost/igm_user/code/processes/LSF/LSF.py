"""
LSF process module for IGM.

Wraps the Kori-ULB level-set function (LSFfunction.py) so it can be plugged
into IGM as a standard process with initialize / update / finalize hooks.

The level-set field state.LSF tracks the calving front:
    LSF < 0   inside the ice
    LSF = 0   at the calving front
    LSF > 0   in the ocean / ice-free region

It is advected with the calving-corrected velocity field (state.cxcal,
state.cycal) produced by the `calving` module.  An EDT-based signed-distance
re-initialization is applied periodically to keep |grad LSF| ~= 1, which is
required for a robust front extraction.
"""

import numpy as np
import tensorflow as tf
from scipy.ndimage import distance_transform_edt, label
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import bicgstab, spsolve, LinearOperator


def _remove_ice_islands(phi, land_mask, dx, marine_mask=None):
    """
    Drop free-floating ice islands: marine-ice cells (phi<=0, not land) that are
    not part of the largest connected ice body. The reinit otherwise keeps any
    disconnected ice (unreachable-ice sentinel), so calved fragments and numeric
    debris persist as 'ice' forever. We flip such islands to ocean (phi=+dx) so
    the crossing detection registers them as became_ocean and their thk is
    cleared. Returns (phi, islands_mask).

    marine_mask (optional): only islands whose bed is below the lake surface are
    genuine calved fragments and may be flipped to ocean. Disconnected ice above
    the lake surface (high mountain ice caps / nunataks) is real terrestrial ice,
    not debris, so it is left as ice — otherwise it spawns a spurious calving
    front at high elevation.
    """
    ice = (phi <= 0.0) & (~land_mask)
    if not ice.any():
        return phi, np.zeros_like(ice)
    lab, n = label(ice)
    if n <= 1:
        return phi, np.zeros_like(ice)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    main = int(sizes.argmax())
    islands = (lab > 0) & (lab != main)
    if marine_mask is not None:
        islands = islands & marine_mask
    if islands.any():
        phi = phi.copy()
        phi[islands] = float(dx)
    return phi, islands


# ---------------------------------------------------------------------------
# Kori-ULB level set solver
# ---------------------------------------------------------------------------
def LSFfunction(LSF, cfg, dt, u, v, node, nodes, VM, MASK):
    """
    Kori-ULB
    Calculate the Level Set Function (LSF) for following the calving front.
    Used in the calving algorithms
    Still under development
    """

    epsilon = 1e-2
    dx      = float(cfg.processes.LSF.spat)
    mismip  = int(cfg.processes.LSF.mismip)

    dtdx2 = epsilon * dt / (dx ** 2)
    dtdx = dt / dx

    imax, jmax = LSF.shape

    MASKb = np.zeros((imax, jmax))
    MASKb[1:imax - 1, 1:jmax - 1] = 1

    V0 = np.full((imax, jmax),  4.0 * dtdx2)
    V1 = np.full((imax, jmax), -dtdx2)
    V2 = np.full((imax, jmax), -dtdx2)
    V3 = np.full((imax, jmax), -dtdx2)
    V4 = np.full((imax, jmax), -dtdx2)

    MU = np.ones((imax, jmax), dtype=int)
    MU[u <= 0] = 2
    MU[MASKb == 0] = 0

    MV = np.ones((imax, jmax), dtype=int)
    MV[v <= 0] = 2
    MV[MASKb == 0] = 0

    V0a = np.zeros((imax, jmax))
    V1a = np.zeros((imax, jmax))
    V2a = np.zeros((imax, jmax))
    V3a = np.zeros((imax, jmax))
    V4a = np.zeros((imax, jmax))

    V0a[MU == 1]  =  u[MU == 1]
    V2a[MU == 1]  = -u[MU == 1]
    V0a[MU == 2] += -u[MU == 2]
    V1a[MU == 2]  =  u[MU == 2]
    V0a[MV == 1] +=  v[MV == 1]
    V4a[MV == 1]  = -v[MV == 1]
    V0a[MV == 2] -=  v[MV == 2]
    V3a[MV == 2]  =  v[MV == 2]

    V0 += V0a * dtdx
    V1 += V1a * dtdx
    V2 += V2a * dtdx
    V3 += V3a * dtdx
    V4 += V4a * dtdx

    V1[:, -1] = 0.0
    V2[:,  0] = 0.0
    V3[-1, :] = 0.0
    V4[ 0, :] = 0.0

    R0 = LSF.copy()

    V10 = np.zeros((imax, jmax))
    V11 = np.zeros((imax, jmax))

    wholemask = imax * jmax - np.sum(MASK)
    if wholemask != 0 and mismip >= 1:
        MASKb = np.zeros((imax, jmax))
        MASKb[0, 1:jmax-1] = 1
        V0[MASKb == 1] = 0
        V10[MASKb == 1] = -1
        R0[MASKb == 1] = 0

        if mismip == 1:
            MASKb = np.zeros((imax, jmax))
            MASKb[imax-1, 1:jmax-1] = 1
            V0[MASKb == 1] = 0
            V11[MASKb == 1] = -1
            R0[MASKb == 1] = 0
        else:
            MASKb = np.zeros((imax, jmax))
            MASKb[1:imax-1, 0] = 1
            V0[MASKb == 1] = 0
            V11[MASKb == 1] = -1
            R0[MASKb == 1] = 0

    nod = node.ravel('F')
    v0f  = V0.ravel('F');  v1f  = V1.ravel('F');  v2f  = V2.ravel('F')
    v3f  = V3.ravel('F');  v4f  = V4.ravel('F')
    v10f = V10.ravel('F'); v11f = V11.ravel('F')

    nodeV1  = np.roll(node, -1, axis=1).ravel('F')
    nodeV2  = np.roll(node,  1, axis=1).ravel('F')
    nodeV3  = np.roll(node, -1, axis=0).ravel('F')
    nodeV4  = np.roll(node,  1, axis=0).ravel('F')

    if mismip >= 1:
        nodeV10 = np.roll(node, -2, axis=0).ravel('F')
        if mismip == 1:
            nodeV11 = np.roll(node, 2, axis=0).ravel('F')
        else:
            nodeV11 = np.roll(node, -2, axis=1).ravel('F')
    else:
        nodeV10 = np.zeros(imax * jmax, dtype=int)
        nodeV11 = np.zeros(imax * jmax, dtype=int)

    vm_flat = VM.ravel('F').astype(int)

    V_vals = np.concatenate([
        v0f[vm_flat == 1] + 1,
        v1f[v1f   != 0],  v2f[v2f   != 0],
        v3f[v3f   != 0],  v4f[v4f   != 0],
        v10f[v10f != 0],  v11f[v11f != 0],
        np.ones(np.sum(vm_flat == 0)),
    ])
    rows = np.concatenate([
        nod[vm_flat == 1],
        nod[v1f  != 0],  nod[v2f  != 0],
        nod[v3f  != 0],  nod[v4f  != 0],
        nod[v10f != 0],  nod[v11f != 0],
        nod[vm_flat == 0],
    ])
    cols = np.concatenate([
        nod[vm_flat == 1],
        nodeV1[v1f  != 0],  nodeV2[v2f  != 0],
        nodeV3[v3f  != 0],  nodeV4[v4f  != 0],
        nodeV10[v10f != 0], nodeV11[v11f != 0],
        nod[vm_flat == 0],
    ])

    n_nodes = imax * jmax
    A = csr_matrix((V_vals, (rows, cols)), shape=(n_nodes, n_nodes))
    R = R0.ravel('F').astype(float)

    D_inv = np.where(A.diagonal() == 0, 1.0, 1.0 / A.diagonal())
    M_jac = LinearOperator(A.shape, matvec=lambda x: x * D_inv)

    s, flag = bicgstab(A, R, atol=1e-3, maxiter=40, M=M_jac)
    if flag != 0:
        s = spsolve(A, R)

    LSF_flat = LSF.ravel('F').copy()
    LSF_flat[vm_flat == 1] = s[vm_flat == 1]
    return LSF_flat.reshape((imax, jmax), order='F')


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _signed_distance_from_ice(ice_mask, dx):
    """
    Signed distance to the ice margin: <= 0 on ice, > 0 off ice, everywhere in
    the domain. Must stay identical to the construction in
    inputs/lsf_initial.py, so that a reinit is a no-op on a field that is
    already a proper SDF and init/reinit never disagree about ice extent.
    """
    if not ice_mask.any() or ice_mask.all():
        return np.full(ice_mask.shape, -dx if ice_mask.all() else dx,
                       dtype=np.float64)
    d_in  = distance_transform_edt( ice_mask) * dx
    d_out = distance_transform_edt(~ice_mask) * dx
    return d_out - d_in


def _signed_distance_edt(phi, dx):
    """Re-initialize phi as a signed distance field using the EDT."""
    inside = phi < 0
    if not inside.any() or inside.all():
        return phi.astype(np.float64, copy=True)
    d_in  = distance_transform_edt( inside) * dx
    d_out = distance_transform_edt(~inside) * dx
    return d_out - d_in


import numpy as np
import heapq

def signed_distance_fmm(phi, dx):
    """
    Fast Marching Method (FMM) for signed distance reinitialization.

    Steps:
    1. Detect interface using sign change
    2. Initialize subgrid distances at the interface
    3. Propagate using FMM to solve |grad(phi)| = 1
    4. Restore sign

    Parameters
    ----------
    phi : 2D array
        Level set function
    dx : float
        Grid spacing

    Returns
    -------
    sdf : 2D array
        Signed distance function
    """

    phi = phi.astype(np.float64)
    sign = np.sign(phi)
    abs_phi = np.abs(phi)

    nx, ny = phi.shape

    # ----------------------------------
    # Step 1: Detect interface
    # ----------------------------------
    interface = np.zeros_like(phi, dtype=bool)
    d0 = np.full_like(phi, np.inf)

    for i in range(nx):
        for j in range(ny):
            for di, dj in [(1,0), (-1,0), (0,1), (0,-1)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    if sign[i,j] * sign[ni,nj] < 0:
                        interface[i,j] = True
                        denom = abs_phi[i,j] + abs_phi[ni,nj]
                        if denom > 0:
                            d = abs_phi[i,j] / denom * dx
                            d0[i,j] = min(d0[i,j], d)

    # ----------------------------------
    # Step 2: Initialize FMM structures
    # ----------------------------------
    KNOWN = 0
    TRIAL = 1
    FAR   = 2

    status = np.full_like(phi, FAR, dtype=int)
    dist   = np.full_like(phi, np.inf)

    heap = []

    # Initialize interface points
    for i in range(nx):
        for j in range(ny):
            if interface[i,j]:
                dist[i,j] = d0[i,j]
                status[i,j] = KNOWN

                # push neighbors into heap
                for di, dj in [(1,0), (-1,0), (0,1), (0,-1)]:
                    ni, nj = i+di, j+dj
                    if 0 <= ni < nx and 0 <= nj < ny:
                        if status[ni,nj] == FAR:
                            status[ni,nj] = TRIAL
                            heapq.heappush(heap, (dist[i,j] + dx, ni, nj))

    # ----------------------------------
    # Step 3: FMM propagation
    # ----------------------------------
    def solve_eikonal(i, j):
        vals = []

        for di, dj in [(1,0), (-1,0), (0,1), (0,-1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < nx and 0 <= nj < ny:
                if status[ni,nj] == KNOWN:
                    vals.append(dist[ni,nj])

        if len(vals) == 0:
            return np.inf

        vals.sort()

        if len(vals) == 1:
            return vals[0] + dx

        a, b = vals[0], vals[1]

        if abs(a - b) >= dx:
            return min(a, b) + dx

        # solve quadratic
        return (a + b + np.sqrt(2*dx*dx - (a - b)**2)) / 2

    while heap:
        d, i, j = heapq.heappop(heap)

        if status[i,j] == KNOWN:
            continue

        dist[i,j] = d
        status[i,j] = KNOWN

        for di, dj in [(1,0), (-1,0), (0,1), (0,-1)]:
            ni, nj = i+di, j+dj
            if 0 <= ni < nx and 0 <= nj < ny:

                if status[ni,nj] != KNOWN:
                    new_d = solve_eikonal(ni, nj)

                    if status[ni,nj] == FAR:
                        dist[ni,nj] = new_d
                        status[ni,nj] = TRIAL
                        heapq.heappush(heap, (new_d, ni, nj))

                    elif status[ni,nj] == TRIAL:
                        if new_d < dist[ni,nj]:
                            dist[ni,nj] = new_d
                            heapq.heappush(heap, (new_d, ni, nj))

    # ----------------------------------
    # Step 4: Restore sign
    # ----------------------------------
    sdf = dist.copy()
    sdf[sign < 0] *= -1

    return sdf

def _signed_distance_subcell(phi, dx):
    """
    Subcell-aware SDF reinitialization.

    The vanilla EDT in `_signed_distance_edt` measures Euclidean distance
    between cell centres - so the smallest non-zero distance it ever assigns
    is dx, even though the true zero contour typically sits *between* cells
    at a sub-grid offset. This systematically inflates the magnitude of phi
    near the front by up to dx/2 per reinit, which the upwind scheme then
    interprets as the front sitting deeper inside than it really is. Over
    many reinits this is the dominant non-physical drift on curved fronts.

    Fix (Russo-Smereka / Min):
      1. At every cell with at least one opposite-sign 4-neighbor, compute
         the linear-interpolated distance to the zero crossing on the
         shared edge, and take the minimum over all such crossings.
      2. Use these front cells as Dirichlet sources for an EDT-from-indices
         propagation: every other cell's distance is (cell-distance to
         nearest front cell) + (subcell offset of that front cell).
      3. Restore the sign from the original phi.

    This is a band-limited approximation to fast marching - exact at the
    front (within linear interpolation), and a small constant-factor worse
    than FMM far from it. Plenty for level-set transport in IGM.
    """
    inside = phi < 0
    if not inside.any() or inside.all():
        return phi.astype(np.float64, copy=True)

    abs_phi = np.abs(phi)
    sign    = np.sign(phi)
    d_sub   = np.full(phi.shape, np.inf, dtype=np.float64)

    # Linear-interpolated subcell distance along each shared edge.
    # For cells (a, b) with opposite signs, the zero crossing sits at
    #   |phi_a| / (|phi_a| + |phi_b|) of the way from a to b,
    # giving each cell its own (sub-dx) distance to that crossing.
    def _update(a_slice, b_slice, sign_change):
        denom = abs_phi[a_slice] + abs_phi[b_slice]
        # Avoid 0/0 at exact zeros; sign_change requires opposite signs so
        # at least one of |phi_a|, |phi_b| is strictly positive.
        with np.errstate(divide='ignore', invalid='ignore'):
            da = np.where(sign_change, abs_phi[a_slice] / denom * dx, np.inf)
            db = np.where(sign_change, abs_phi[b_slice] / denom * dx, np.inf)
        np.minimum(d_sub[a_slice], da, out=d_sub[a_slice])
        np.minimum(d_sub[b_slice], db, out=d_sub[b_slice])

    # Horizontal neighbours (axis 1)
    sc_x = (sign[:, :-1] * sign[:, 1:]) < 0
    _update((slice(None), slice(None, -1)), (slice(None), slice(1, None)), sc_x)
    # Vertical neighbours (axis 0)
    sc_y = (sign[:-1, :] * sign[1:, :]) < 0
    _update((slice(None, -1), slice(None)), (slice(1, None), slice(None)), sc_y)

    front = np.isfinite(d_sub)
    if not front.any():
        # No sign change anywhere -> fall back to vanilla EDT.
        return _signed_distance_edt(phi, dx)

    # Propagate: each non-front cell inherits its nearest front cell's
    # subcell distance, plus its own Euclidean offset to that cell.
    dist_cells, (ii_n, jj_n) = distance_transform_edt(
        ~front, return_indices=True
    )
    total = dist_cells * dx + d_sub[ii_n, jj_n]
    total[front] = d_sub[front]

    return np.where(inside, -total, total)


def _marine_front_mask(ice_mask, ocean_mask):
    """
    Calving front = ice cells (thk>0, on water) that have at least one
    ocean 4-neighbour. Ice cells adjacent only to land are *not* part of
    the front and the LSF zero contour must not run along them.
    """
    front = np.zeros_like(ice_mask, dtype=bool)
    front[1:,  :] |= ice_mask[1:,  :] & ocean_mask[:-1, :]
    front[:-1, :] |= ice_mask[:-1, :] & ocean_mask[1:,  :]
    front[:, 1:]  |= ice_mask[:, 1:]  & ocean_mask[:, :-1]
    front[:, :-1] |= ice_mask[:, :-1] & ocean_mask[:, 1:]
    return front


def _signed_distance_from_front(ice_mask, ocean_mask, land_mask, dx,
                                land_value):
    """
    Geodesic SDF on the active domain Omega = ice ∪ ocean.

    Land cells (terrestrial coast + nunataks) are obstacles: masked out
    of the FMM, so the distance wave is forced to travel AROUND rock,
    not through it. The only zero-contour of phi is the marine calving
    front; |grad phi| = 1 on Omega (which the upwind advection requires).

    Sign convention:
        phi > 0  on ocean
        phi < 0  on ice
        phi = -land_value  on land (sentinel; never advected, never reinit)
    """
    import skfmm

    active = ice_mask | ocean_mask
    if (not ice_mask.any()) or (not ocean_mask.any()) or (not active.any()):
        return np.full(ice_mask.shape, -land_value, dtype=np.float64)

    front = _marine_front_mask(ice_mask, ocean_mask)
    if not front.any():
        # Ice and ocean exist but disjoint - no calving front at all.
        return np.full(ice_mask.shape, -land_value, dtype=np.float64)

    # Seed: +1 on ocean, -1 on ice. skfmm interpolates the zero contour
    # subcell-wise between opposite-signed neighbours, so the front sits
    # exactly between an ice and an ocean cell - the ~dx/2 inflation
    # near the front that plagued the old EDT path is gone.
    phi_seed = np.where(ocean_mask, 1.0, -1.0)

    # mask=land_mask makes skfmm treat land as impassable. Result is the
    # geodesic distance on Omega.
    phi_seed_masked = np.ma.MaskedArray(phi_seed, mask=land_mask)
    sdf_masked = skfmm.distance(phi_seed_masked, dx=float(dx))

    phi = np.asarray(np.ma.filled(sdf_masked, -land_value), dtype=np.float64)
    phi[land_mask] = -land_value
    # Cells in Ω that the FMM could not reach (separated from the marine
    # front by land) come back with the negative fill value, which would
    # be re-classified as ice on the next _refresh_omask. Stamp them with
    # the correct-sign sentinel so OMASK from sign(phi) keeps each on its
    # own side.
    unreachable_ocean = ocean_mask & (phi < 0)
    phi[unreachable_ocean] = +land_value
    unreachable_ice = ice_mask & (phi >= 0)
    phi[unreachable_ice] = -float(dx)
    return phi


def _initial_lsf_from_thk(thk_np, dx):
    """
    Backwards-compatible whole-ice SDF (kept for callers that don't have
    masks). NOT used by initialize() any more -- prefer
    _signed_distance_from_front, which anchors phi=0 only to the marine
    front.
    """
    ice = thk_np > 0.0
    if not ice.any():
        return np.full(thk_np.shape, dx, dtype=np.float64)
    if ice.all():
        return np.full(thk_np.shape, -dx, dtype=np.float64)
    d_in  = distance_transform_edt( ice) * dx
    d_out = distance_transform_edt(~ice) * dx
    return d_out - d_in

def _extension_velocity(u, v, phi, dx, band_width=None, land_mask=None):
    """ under development!!!!
    Adalsteinsson-Sethian extension velocities.

    For each cell, replace (u, v) with the velocity at its nearest front cell,
    where "front" = cells whose 4-neighborhood spans a sign change in phi.
    When phi is a true SDF, "nearest in Euclidean distance" coincides with
    the FMM characteristic, so the resulting field satisfies grad V . grad phi
    = 0 (V is constant along level-set normals) - exactly the property that
    keeps phi a signed-distance function under advection.

    band_width (metres, optional): if given, only cells within band_width of
        the front are overwritten; beyond the band the original (u, v) is kept.
        Useful when you trust the physical velocity far from the front.
    land_mask (bool array, optional): cells where (u, v) must remain zero
        (no flow on land). Re-applied after extension.
    """
    sign = np.sign(phi)
    front = np.zeros_like(phi, dtype=bool)
    sx = (sign[:-1, :] * sign[1:, :]) < 0    # sign change across i
    front[:-1, :] |= sx
    front[1:,  :] |= sx
    sy = (sign[:, :-1] * sign[:, 1:]) < 0    # sign change across j
    front[:, :-1] |= sy
    front[:, 1:]  |= sy

    if not front.any():
        return u.copy(), v.copy()

    # distance_transform_edt(mask, return_indices=True) gives, for each cell,
    # the index of the nearest "True" cell in the *background* (cells where
    # the input is 0). So pass `~front`: front cells become the "zeros" we
    # want to be nearest to.
    dist_cells, (ii_n, jj_n) = distance_transform_edt(
        ~front, return_indices=True
    )
    dist = dist_cells * dx

    u_ext = u[ii_n, jj_n].copy()
    v_ext = v[ii_n, jj_n].copy()

    if band_width is not None:
        outside = dist > band_width
        u_ext[outside] = u[outside]
        v_ext[outside] = v[outside]

    if land_mask is not None:
        u_ext[land_mask] = 0.0
        v_ext[land_mask] = 0.0

    return u_ext, v_ext


def _update_thk_from_lsf(state, phi_old, phi_new, u, v, min_thk=1.0,
                          ratio_density=0.893):
    """
    Adjust ice thickness on cells where the LSF zero level set just crossed.

      - advance (phi_old > 0, phi_new <= 0): newly ice-covered cell.
        Estimate surface elevation from already-ice-covered neighbors lying in
        the upstream half-plane (relative to local velocity), then derive thk
        using the floatation condition (lsurf = -ratio*thk) for floating cells
        or thk = usurf_est - topg for grounded cells.
      - retreat (phi_old <= 0, phi_new > 0): cell just exposed to ocean.
        Remove all ice.

    Crossings are honoured everywhere, land included: the level set now spans
    the whole domain and owns the ice extent, so a cell the margin sweeps over
    must gain or lose ice regardless of what its bed is.
    """
    thk  = state.thk.numpy().astype(np.float64)
    topg = state.topg.numpy().astype(np.float64)

    # Lower surface: floatation condition for floating cells, bed for grounded.
    lsurf = np.maximum(topg, -ratio_density * thk)

    became_ice   = (phi_old >  0.0) & (phi_new <= 0.0)
    became_ocean = (phi_old <= 0.0) & (phi_new >  0.0)

    # Retreat: strip ice from cells now on the ocean side of the front.
    thk[became_ocean] = 0.0

    if became_ice.any():
        usurf    = lsurf + thk   # consistent with floatation for floating cells
        ice_mask = thk > 0.0
        imax, jmax = thk.shape

        for i, j in np.argwhere(became_ice):
            # Upstream offset (cell the flow is coming from): opposite of velocity sign.
            sj = int(np.sign(u[i, j]))   # x-axis ~ columns (j)
            si = int(np.sign(v[i, j]))   # y-axis ~ rows    (i)
            dj_up = -sj
            di_up = -si

            di_range = (di_up - 1, di_up, di_up + 1) if si != 0 else (-1, 0, 1)
            dj_range = (dj_up - 1, dj_up, dj_up + 1) if sj != 0 else (-1, 0, 1)

            candidates = []
            for di in di_range:
                for dj in dj_range:
                    if di == 0 and dj == 0:
                        continue
                    ni, nj = i + di, j + dj
                    if 0 <= ni < imax and 0 <= nj < jmax and ice_mask[ni, nj]:
                        candidates.append(usurf[ni, nj])

            # Fallback: any ice-covered 8-neighbor (e.g. stagnant velocity at front).
            if not candidates:
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        if di == 0 and dj == 0:
                            continue
                        ni, nj = i + di, j + dj
                        if 0 <= ni < imax and 0 <= nj < jmax and ice_mask[ni, nj]:
                            candidates.append(usurf[ni, nj])

            if candidates:
                usurf_est = float(np.mean(candidates))
            else:
                # Fallback: floating cell at minimum thickness
                usurf_est = (1.0 - ratio_density) * min_thk

            # Floatation-aware thickness assignment:
            #   floating → thk = usurf / (1 - ratio),  lsurf = -ratio * thk
            #   grounded → thk = usurf - topg  (original formula)
            thk_float   = usurf_est / max(1.0 - ratio_density, 1e-6)
            lsurf_float = -ratio_density * thk_float
            if lsurf_float > topg[i, j]:        # cell is floating
                thk[i, j] = max(thk_float, min_thk)
            else:                                # cell is grounded
                thk[i, j] = max(usurf_est - topg[i, j], min_thk)

            # Update ice_mask and usurf in-place so subsequent cells in this
            # same batch can use this cell as a thickness source. Without this,
            # cells only adjacent to other newly-iced cells (not pre-existing
            # ice) fall through to the min_thk fallback when many cells advance
            # simultaneously (e.g. 30 cells in a 10-yr LSF update interval).
            ice_mask[i, j] = True
            lsurf_ij = max(topg[i, j], -ratio_density * thk[i, j])
            usurf[i, j] = lsurf_ij + thk[i, j]

    return thk


def _assign(var, arr):
    """Assign a numpy array to a state field whether it is a tf.Variable or a plain tensor."""
    if isinstance(var, tf.Variable):
        var.assign(arr)
    # EagerTensors are immutable; callers must rebind the attribute themselves.


def _reinit_pde(phi, dx, dtau, n_iter):
    """
    Iterative PDE reinitialisation in pseudo-time (Sussman scheme with the
    Russo-Smereka 2000 sub-cell interface fix).

    Solves        phi_tau + sign(phi0)(|grad phi| - 1) = 0
    over `n_iter` pseudo-time steps of size `dtau`, restoring |grad phi| ~ 1
    around the front. Unlike the EDT/FMM reinit (which rebuilds phi from the
    binary ice/ocean sign mask and so snaps the front to cell centres), the
    Russo-Smereka correction freezes the *sub-grid* zero contour, which is the
    term that removes the cell-quantisation / advance-overshoot bias.

    Parameters
    ----------
    phi    : 2D float array      current (advected) level-set field
    dx     : float               grid spacing (m); square grid assumed
    dtau   : float               pseudo-timestep (m). Stability: dtau <= 0.5*dx
    n_iter : int                 number of pseudo-time iterations
    """
    phi  = phi.astype(np.float64).copy()
    phi0 = phi.copy()

    # Narrow band: only reinitialise cells within `band` of the front. The
    # reinit can only carry distance information n_iter*dtau away from the
    # interface in n_iter steps, and touching the flat far-field (|grad|=0)
    # would make the Sussman update ramp phi toward +/-inf over many reinit
    # events. Freezing the far-field both fixes that divergence and is cheaper.
    band = float(n_iter) * dtau
    band_mask = np.abs(phi0) <= band

    # Smoothed, frozen sign of the initial field (avoids stationary-point jitter)
    S = phi0 / np.sqrt(phi0 ** 2 + dx ** 2)

    # Russo-Smereka sub-cell distance D = dx * phi0 / |grad phi0|  (central diff)
    gx0 = np.zeros_like(phi0); gy0 = np.zeros_like(phi0)
    gx0[:, 1:-1] = (phi0[:, 2:] - phi0[:, :-2]) / 2.0
    gy0[1:-1, :] = (phi0[2:, :] - phi0[:-2, :]) / 2.0
    grad0 = np.sqrt(gx0 ** 2 + gy0 ** 2)
    D = np.where(grad0 > 1e-6, dx * phi0 / np.maximum(grad0, 1e-6), 0.0)

    # Interface cells: sign change of phi0 with any 4-neighbour
    sc = np.zeros(phi0.shape, dtype=bool)
    flip_x = phi0[:, :-1] * phi0[:, 1:] < 0
    flip_y = phi0[:-1, :] * phi0[1:, :] < 0
    sc[:, :-1] |= flip_x; sc[:, 1:] |= flip_x
    sc[:-1, :] |= flip_y; sc[1:, :] |= flip_y

    sgn0 = np.sign(phi0)

    for _ in range(int(n_iter)):
        # One-sided differences, edge-clamped (no flux across the domain rim)
        a = np.zeros_like(phi); b = np.zeros_like(phi)
        c = np.zeros_like(phi); d = np.zeros_like(phi)
        a[:, 1:]  = (phi[:, 1:] - phi[:, :-1]) / dx   # backward x
        b[:, :-1] = (phi[:, 1:] - phi[:, :-1]) / dx   # forward  x
        c[1:, :]  = (phi[1:, :] - phi[:-1, :]) / dx   # backward y
        d[:-1, :] = (phi[1:, :] - phi[:-1, :]) / dx   # forward  y

        ap = np.maximum(a, 0.0); am = np.minimum(a, 0.0)
        bp = np.maximum(b, 0.0); bm = np.minimum(b, 0.0)
        cp = np.maximum(c, 0.0); cm = np.minimum(c, 0.0)
        dp = np.maximum(d, 0.0); dm = np.minimum(d, 0.0)

        # Godunov |grad phi| upwinded on the frozen sign
        grad_p = np.sqrt(np.maximum(ap ** 2, bm ** 2) + np.maximum(cp ** 2, dm ** 2))
        grad_m = np.sqrt(np.maximum(am ** 2, bp ** 2) + np.maximum(cm ** 2, dp ** 2))
        grad = np.where(phi0 > 0, grad_p, np.where(phi0 < 0, grad_m, 0.0))

        phi_interior = phi - dtau * S * (grad - 1.0)
        phi_rs       = phi - (dtau / dx) * (sgn0 * np.abs(phi) - D)
        phi_upd      = np.where(sc, phi_rs, phi_interior)
        # Only update the narrow band; freeze the far-field at its incoming value.
        phi = np.where(band_mask, phi_upd, phi)

    return phi


def _reinit_front_at_x(state, lsf_cfg, x_km, dx):
    """
    One-time front reset: zero thk east of x_km, then rebuild OMASK/LSF.
    Called from update() when reinit_time is reached.
    """
    x_np    = state.x.numpy() if hasattr(state.x, "numpy") else np.asarray(state.x)
    thk_np  = state.thk.numpy().astype(np.float64)
    topg_np = state.topg.numpy().astype(np.float64)

    trunc = x_np > x_km * 1000.0
    thk_np[:, trunc] = 0.0
    thk_f32 = thk_np.astype(np.float32)
    if isinstance(state.thk, tf.Variable):
        state.thk.assign(thk_f32)
    else:
        state.thk = tf.Variable(thk_f32, trainable=False)

    if hasattr(state, "usurf"):
        usurf_f32 = (topg_np + thk_np).astype(np.float32)
        if isinstance(state.usurf, tf.Variable):
            state.usurf.assign(usurf_f32)
        else:
            state.usurf = tf.Variable(usurf_f32, trainable=False)

    # Rebuild the level set from the truncated ice, then let _refresh_omask
    # derive OMASK from it, so this path uses the same rule as every other.
    # (It previously classified ocean as topg <= 0.0, disagreeing with
    # lsf_initial.sea_level, and re-pinned a frozen init land mask.)
    ice_mask = thk_np > 1.0
    phi = _signed_distance_from_ice(ice_mask, dx)
    phi_f32 = phi.astype(np.float32)
    if isinstance(state.LSF, tf.Variable):
        state.LSF.assign(phi_f32)
    else:
        state.LSF = tf.Variable(phi_f32, trainable=False)

    # OMASK / ice_mask / ocean_mask / land_mask / cf_mask all follow from the
    # freshly-built phi.
    _refresh_omask(state)

    msg = (f"LSF: one-time front reinit at t={float(state.t.numpy()):.0f} yr — "
           f"ice truncated at x={x_km:.0f} km "
           f"(ice={int(state.ice_mask.numpy().sum())}, "
           f"ocean={int(state.ocean_mask.numpy().sum())})")
    print(msg)


def _compute_cf_mask(ice_mask, ocean_mask, land_mask):
    """
    Calving-front mask = ice cells with at least one OCEAN 4-neighbour, with
    land cells excluded. This is the *current* ice/ocean interface and is the
    only place a prescribed front velocity is applied. It is recomputed every
    call to update() (before advection, and again after the OMASK refresh)
    so that as the front retreats, the velocity follows the new interface.
    """
    cf = _marine_front_mask(ice_mask, ocean_mask)
    cf &= ~land_mask
    return cf


def _refresh_omask(state, eps_thk=1e-3):
    """
    Re-derive OMASK / ice_mask / ocean_mask from the current LSF.

    OMASK is a pure function of (sign(LSF), topg):

        OMASK = -1  where LSF <= 0                  -> ice
        OMASK = +1  where LSF >  0 and topg <= sea  -> ocean
        OMASK =  0  where LSF >  0 and topg >  sea  -> bare land (no ice, no ocean)

    (LSF = 0 is the front itself and is tied to the ice side.) This matches the
    classification in inputs/lsf_initial.py, with `LSF <= 0` standing in for
    `thk > eps_thk`: after initialisation the level set -- not thk -- is what
    decides where ice is, and thk is then forced to agree (ice is stripped
    wherever OMASK != -1).

    Every category is re-derived every call, so a cell that gains or loses ice
    is reflected immediately. Nothing is frozen at init: the previous version
    pinned OMASK=0 on a frozen init-time land mask, which meant OMASK=-1 did
    not mean "has ice" and ice extent could not be read off the level set.
    """
    lsf_np  = state.LSF.numpy()  if hasattr(state.LSF,  "numpy") else np.asarray(state.LSF)
    topg_np = state.topg.numpy() if hasattr(state.topg, "numpy") else np.asarray(state.topg)
    sea_level = float(getattr(state, "_lsf_sea_level", 0.0))

    ice_mask   = lsf_np <= 0.0
    ocean_mask = (~ice_mask) & (topg_np <= sea_level)
    land_mask  = (~ice_mask) & (topg_np >  sea_level)

    OMASK = np.zeros(lsf_np.shape, dtype=np.int8)
    OMASK[ice_mask]   = -1
    OMASK[ocean_mask] = +1

    state.OMASK.assign(OMASK.astype(np.float32))
    state.ice_mask   = tf.constant(ice_mask)
    state.ocean_mask = tf.constant(ocean_mask)
    state.land_mask  = tf.constant(land_mask)
    # cf_mask follows the refreshed ice/ocean interface. Saved on state so
    # downstream consumers (diagnostics, ncdf writer) see the live front.
    cf = _compute_cf_mask(ice_mask, ocean_mask, land_mask)
    if isinstance(getattr(state, "cf_mask", None), tf.Variable):
        state.cf_mask.assign(cf.astype(np.float32))
    else:
        state.cf_mask = tf.Variable(cf.astype(np.float32))


def _apply_rim_outflow(phi, keep_frozen):
    """
    Zero-normal-gradient (Neumann) outflow boundary condition on the domain rim.

    LSFfunction freezes the entire rim (initialize() sets VM=0 on rows/cols 0
    and -1) and only writes the implicit solve back to VM==1 cells, so without
    a boundary condition the level set is pinned wherever the front meets the
    domain edge - the interior front translates but the boundary rows stay put
    (the "front moves, boundary frozen" artefact). The mismip>=1 path has its
    own V10/V11 extrapolation; this is the equivalent for the mismip==0 path.

    Copy each first interior line onto its rim so phi advects out through the
    boundary. Cells flagged in keep_frozen (land / marine-confined terrestrial
    sentinels) retain their value so the front can't bleed onto rock at the rim.
    """
    out = phi.copy()
    out[0, :]  = phi[1, :]
    out[-1, :] = phi[-2, :]
    out[:, 0]  = phi[:, 1]
    out[:, -1] = phi[:, -2]
    return np.where(keep_frozen, phi, out)


# ---------------------------------------------------------------------------
# IGM hooks
# ---------------------------------------------------------------------------
def initialize(cfg, state):
    if "time" not in cfg.processes:
        raise ValueError("The 'time' module is required for the 'LSF' module.")

    lsf_cfg = cfg.processes.LSF

    thk_np  = state.thk.numpy()  if hasattr(state.thk,  "numpy") else np.asarray(state.thk)
    topg_np = state.topg.numpy() if hasattr(state.topg, "numpy") else np.asarray(state.topg)

    # Auto-derive grid spacing from the actual state grid. The config field
    # `spat` exists for backwards compatibility with the Kori-ULB port but is
    # a known footgun (mismatch with the real dx silently corrupts the
    # advection scaling). Always trust state.dx.
    dx_actual = float(state.dx) if hasattr(state, "dx") else float(state.x[1] - state.x[0])
    if abs(float(lsf_cfg.spat) - dx_actual) > 1e-6:
        msg = (f"LSF: configured spat={float(lsf_cfg.spat)} m does not match "
               f"grid dx={dx_actual} m - overriding spat to grid dx.")
        if hasattr(state, "logger"):
            state.logger.warning(msg)
        else:
            print(msg)
        try:
            from omegaconf import OmegaConf
            OmegaConf.set_struct(lsf_cfg, False)
        except Exception:
            pass
        lsf_cfg.spat = dx_actual
    dx = dx_actual

    # OMASK / LSF must come from input.nc (built by the `lsf_initial` helper
    # in igm/inputs/lsf_initial.py). That helper uses the raw full-domain
    # Millan thickness to anchor the marine front; rebuilding here from the
    # glacier-mask-clipped state.thk would silently produce a different front,
    # so we now require the precomputed fields and fail loudly if absent.
    if not (hasattr(state, "OMASK") and hasattr(state, "LSF")):
        raise RuntimeError(
            "LSF: input.nc is missing precomputed OMASK/LSF fields. "
            "Re-run the oggm_shop input pipeline with "
            "inputs.oggm_shop.compute_lsf_initial=True (default), or use the "
            "lsf_initial input module."
        )

    OMASK_np  = state.OMASK.numpy() if hasattr(state.OMASK, "numpy") \
                else np.asarray(state.OMASK)
    OMASK_int = np.rint(OMASK_np).astype(np.int8)
    ice_mask   = OMASK_int == -1
    land_mask  = OMASK_int ==  0
    ocean_mask = OMASK_int == +1
    msg = (f"LSF: using precomputed input.nc fields "
           f"(ice={int(ice_mask.sum())}, land={int(land_mask.sum())}, "
           f"ocean={int(ocean_mask.sum())})")
    if hasattr(state, "logger"):
        state.logger.info(msg)
    else:
        print(msg)

    # Land-mask freeze (VM=0 + sentinel) is only meaningful when there is a
    # genuine ice/ocean interface that the front must respect. For purely
    # Store / overwrite OMASK on state with a float32 view (downstream
    # ncdf writers and OMASK.assign(...) calls expect a tf.Variable).
    OMASK_f = OMASK_int.astype(np.float32)
    if isinstance(getattr(state, "OMASK", None), tf.Variable):
        state.OMASK.assign(OMASK_f)
    else:
        state.OMASK = tf.Variable(OMASK_f)

    state.land_mask  = tf.constant(land_mask)
    state.ocean_mask = tf.constant(ocean_mask)
    state.ice_mask   = tf.constant(ice_mask)

    # Sea level separating ocean (topg <= sea_level) from bare land, used by
    # _refresh_omask to split the LSF > 0 side. It MUST match the value
    # lsf_initial used to build the initial OMASK, or init and the first
    # refresh will disagree about which ice-free cells are ocean; take it from
    # there directly rather than keeping a second copy under LSF.
    try:
        state._lsf_sea_level = float(cfg.inputs.lsf_initial.sea_level)
    except Exception:
        state._lsf_sea_level = float(getattr(lsf_cfg, "lake_level", 180.0))
        (state.logger.warning if hasattr(state, "logger") else print)(
            f"LSF: inputs.lsf_initial.sea_level unavailable - falling back to "
            f"sea_level={state._lsf_sea_level} m.")

    # Use the LSF written to input.nc verbatim. lsf_initial built it with
    # exactly the same _signed_distance_from_front routine we'd otherwise
    # call, so this is a true drop-in. No re-anchoring at init.
    phi0 = state.LSF.numpy().astype(np.float64) \
           if hasattr(state.LSF, "numpy") else np.asarray(state.LSF, dtype=np.float64)
    if not isinstance(state.LSF, tf.Variable):
        state.LSF = tf.Variable(phi0.astype(np.float32))

    imax, jmax = phi0.shape

    # Cache constant arrays on state so update() doesn't rebuild them
    state._lsf_node = np.arange(imax * jmax).reshape((imax, jmax), order='F')

    # Only the domain rim is frozen. Land is NOT an obstacle any more: the LSF
    # now spans the whole domain (LSF <= 0 iff ice), so freezing land would pin
    # the ice margin wherever it runs over ground rather than water.
    VM = np.ones((imax, jmax), dtype=np.float64)
    VM[0, :] = 0.0; VM[-1, :] = 0.0
    VM[:, 0] = 0.0; VM[:, -1] = 0.0

    # Marine confinement: freeze every cell whose bed is at/above sea level as a
    # fixed (Dirichlet) obstacle in the LSF advection solve. The front can then
    # only move through marine cells (topg < water_level) and naturally halts at
    # the coastline / grounding line — without overwriting phi (which produced
    # spurious blobs). topg is static so this mask is built once.
    state._lsf_marine_terr = None
    if bool(getattr(lsf_cfg, "confine_to_marine", False)):
        if hasattr(state, "water_level"):
            wl = (state.water_level.numpy().astype(np.float64)
                  if hasattr(state.water_level, "numpy")
                  else np.asarray(state.water_level, dtype=np.float64))
        else:
            wl = 0.0
        terr = topg_np >= wl
        VM[terr] = 0.0
        state._lsf_marine_terr = terr
        print(f"LSF: marine confinement ON — {int(terr.sum())} terrestrial cells "
              f"(topg >= sea level) frozen as obstacles.")
    state._lsf_VM = VM

    state.tlast_lsf  = tf.Variable(cfg.processes.time.start, dtype=tf.float32)
    state._lsf_reinit_counter = 0
    state._lsf_tlast_reinit = float(cfg.processes.time.start)


def update(cfg, state):
    lsf_cfg = cfg.processes.LSF

    # Always enforce thk=0 in ocean cells every timestep, even between full
    # LSF advection updates. Without this, smb_simple adds 0.3 m/yr to every
    # cell (including ocean) and the thk transport advects ice across the
    # calving front between 10-yr LSF clears, leaving a visible ghost-ice
    # layer in the ocean zone at save times.
    if bool(getattr(lsf_cfg, "apply_to_thk", False)) and hasattr(state, "LSF"):
        lsf_np  = state.LSF.numpy() if hasattr(state.LSF, "numpy") else np.asarray(state.LSF)
        ocean_q = lsf_np > 0
        if ocean_q.any():
            thk_np = state.thk.numpy() if hasattr(state.thk, "numpy") else np.asarray(state.thk)
            if (thk_np[ocean_q] > 0).any():
                thk_np[ocean_q] = 0.0
                dtype = state.thk.dtype.as_numpy_dtype if hasattr(state.thk, "dtype") else np.float32
                thk_cleared = tf.constant(thk_np.astype(dtype))
                if isinstance(state.thk, tf.Variable):
                    state.thk.assign(thk_cleared)
                else:
                    state.thk = thk_cleared

    elapsed = float(state.t.numpy() - state.tlast_lsf.numpy())
    # Gate: fire only after at least level_set_update_freq has passed since
    # last call. Set level_set_update_freq=0 to fire every runner tick (i.e.
    # at the iceflow / thk substep cadence). When elapsed=0 (first tick),
    # skip - nothing has happened since init.
    if elapsed <= 0.0 or elapsed < float(lsf_cfg.level_set_update_freq):
        return

    if hasattr(state, "logger"):
        state.logger.info("Update LSF at time : " + str(state.t.numpy()))

    # --- One-time front truncation + LSF reinit at a specified time ----------
    reinit_time  = getattr(lsf_cfg, "reinit_time", None)
    reinit_x_km  = getattr(lsf_cfg, "reinit_truncate_x_km", None)
    if (reinit_time is not None and reinit_x_km is not None
            and not getattr(state, "_lsf_reinit_front_done", False)):
        if float(state.t.numpy()) >= float(reinit_time):
            dx_now = float(lsf_cfg.spat)
            _reinit_front_at_x(state, lsf_cfg, float(reinit_x_km), dx_now)
            state._lsf_reinit_front_done = True

    # Keep OMASK / ice_mask / ocean_mask in sync with the current thk before
    # this step's advection (other processes may have edited thk since last call).
    _refresh_omask(state)

    # Where the level-set advection velocity comes from.
    #
    #   "cxcal" (default)
    #       Advect with cxcal / cycal from the calving module:
    #           c_eff = u_ice - CR * n_hat
    #       the standard kinematic level-set front velocity. The calving module
    #       confines it to cf_mask, so only the calving front is driven and the
    #       upstream level set is untouched.
    #
    #   "uvelsurf_plus_cr_shift" (legacy)
    #       Advect with the raw flow field on every ice cell, then bolt on a
    #       separate uniform retreat, phi += CR*dt. Kept only for comparison.
    #       Two known defects: the raw flow advects the WHOLE ice margin (so
    #       unphysical upstream velocity spikes eat the glacier), and the CR
    #       shift is applied via nearest-front-cell extension with no distance
    #       limit, so the calving rate reaches margins tens of km inland.
    #
    # The legacy mode was introduced because "clamping CR by 167x left the front
    # byte-identical", i.e. cxcal appeared not to drive the front at all. That
    # was the reinit: it re-anchored phi to a cell-quantised mask every step and
    # erased ALL sub-cell front motion regardless of CR. With the reinit fixed
    # (see the reinit block below) cxcal advection moves the front normally, so
    # the workaround is no longer needed.
    if hasattr(lsf_cfg, "calving_retreat"):
        raise ValueError(
            "processes.LSF.calving_retreat has been renamed. Use "
            "front_velocity_source: cxcal (was calving_retreat: false) or "
            "front_velocity_source: uvelsurf_plus_cr_shift (was true). The old "
            "name inverted its meaning -- 'calving_retreat: false' selected the "
            "mode in which the calving module drives the front."
        )
    vel_source = str(getattr(lsf_cfg, "front_velocity_source", "cxcal"))
    if vel_source not in ("cxcal", "uvelsurf_plus_cr_shift"):
        raise ValueError(
            f"Unknown processes.LSF.front_velocity_source={vel_source!r}. "
            f"Use 'cxcal' or 'uvelsurf_plus_cr_shift'."
        )
    legacy_cr_shift = vel_source == "uvelsurf_plus_cr_shift"

    if legacy_cr_shift:
        if hasattr(state, "uvelsurf") and hasattr(state, "vvelsurf"):
            u_tf, v_tf = state.uvelsurf, state.vvelsurf
        else:
            u_tf = v_tf = tf.zeros_like(state.thk)
    elif hasattr(state, "cxcal") and hasattr(state, "cycal"):
        u_tf, v_tf = state.cxcal, state.cycal
    else:
        # cxcal requested but the calving module is not in the process list.
        # Don't silently fall back to the raw flow field -- that is the legacy
        # mode, and it would advect the whole ice margin behind the user's back.
        u_tf = v_tf = tf.zeros_like(state.thk)
        (state.logger.warning if hasattr(state, "logger") else print)(
            "LSF: front_velocity_source=cxcal but state.cxcal/cycal are absent "
            "(is the 'calving' process enabled?). Advection velocity is zero; "
            "the front will only move if a synthetic_* override is set."
        )

    u = u_tf.numpy().astype(np.float64)
    v = v_tf.numpy().astype(np.float64)

    # Legacy mode only: zero the raw flow off ice so ocean-side velocity noise
    # cannot spuriously advect the front. cxcal is already confined to cf_mask
    # by the calving module, so it needs no masking here.
    if legacy_cr_shift:
        _noice = state.thk.numpy() <= 0.0
        u[_noice] = 0.0
        v[_noice] = 0.0

    # Defensive cap on the advection speed. A numerically unstable iceflow
    # solve can spike the surface velocity to unphysical values (observed
    # ~8000 m/yr at steep upstream cells around year 2002); advecting the
    # level set with that speed sweeps the front dozens of cells in a single
    # step, spuriously flipping deep-interior grounded ice to ocean and
    # clearing its thickness for one save (the "year-2002 upstream data gap").
    # Clamp the vector magnitude to max_advect_speed (m/yr) so the front can
    # only move at a physical rate; direction is preserved. Applied only to
    # the real velocity field, before any synthetic override below. Set
    # cfg.processes.LSF.max_advect_speed <= 0 to disable.
    max_speed = float(getattr(lsf_cfg, "max_advect_speed", 2500.0))
    if max_speed > 0.0:
        spd = np.sqrt(u * u + v * v)
        over = spd > max_speed
        if over.any():
            scale = max_speed / spd[over]
            u[over] *= scale
            v[over] *= scale
            (state.logger.info if hasattr(state, "logger") else print)(
                f"LSF: clamped {int(over.sum())} advection-velocity cell(s) to "
                f"{max_speed:.0f} m/yr (max was {float(spd.max()):.0f} m/yr)")

    phi        = state.LSF.numpy().astype(np.float64)
    land_mask  = state.land_mask.numpy()
    ocean_mask = state.ocean_mask.numpy()
    dx         = float(lsf_cfg.spat)

    # --- Optional: replace the ENTIRE (u, v) field with constants. This is
    # the cleanest controlled test: the LSF should translate at exactly
    # (u_const, v_const). Bypasses the iceflow velocity entirely. Set via
    # cfg.processes.LSF.synthetic_uv: [u, v]  (m/yr).
    syn_uv = getattr(lsf_cfg, "synthetic_uv", None)
    if syn_uv is not None:
        u_const, v_const = float(syn_uv[0]), float(syn_uv[1])
        u = np.full_like(u, u_const)
        v = np.full_like(v, v_const)

    # --- Optional: time-varying whole-field velocity override.
    # Schedule format: [[t0, [u0, v0]], [t1, [u1, v1]], ...]
    # Uses the [u, v] pair whose t_i is the largest <= current time.
    # Guarantees a single non-zero component when v=0 (or u=0) is given.
    syn_uv_sched = getattr(lsf_cfg, "synthetic_uv_schedule", None)
    if syn_uv_sched is not None:
        t_now = float(state.t.numpy())
        active_uv = None
        for row in syn_uv_sched:
            if t_now >= float(row[0]):
                active_uv = row[1]
        if active_uv is not None:
            u = np.full_like(u, float(active_uv[0]))
            v = np.full_like(v, float(active_uv[1]))

    # --- Optional: override velocity at the front with a prescribed normal
    # speed. Can be a static scalar (synthetic_front_velocity) or a
    # piecewise-constant time schedule (synthetic_front_velocity_schedule).
    # Schedule format: [[t0, v0], [t1, v1], ...] — use the value whose time
    # is the largest t_i <= current time (null means "off" for that period).
    test_v = getattr(lsf_cfg, "synthetic_front_velocity", None)
    schedule = getattr(lsf_cfg, "synthetic_front_velocity_schedule", None)
    if schedule is not None:
        t_now = float(state.t.numpy())
        for row in schedule:
            if t_now >= float(row[0]):
                sched_val = row[1]
                test_v = float(sched_val) if sched_val is not None else None
    if test_v is not None:
        # Centered differences with edge replication (no periodic wrap).
        phi_x = np.zeros_like(phi)
        phi_y = np.zeros_like(phi)
        phi_x[:, 1:-1] = (phi[:, 2:] - phi[:, :-2]) / (2 * dx)
        phi_x[:,  0]   = (phi[:,  1] - phi[:,  0])  / dx
        phi_x[:, -1]   = (phi[:, -1] - phi[:, -2])  / dx
        phi_y[1:-1, :] = (phi[2:, :] - phi[:-2, :]) / (2 * dx)
        phi_y[ 0,  :]  = (phi[ 1, :] - phi[ 0,  :]) / dx
        phi_y[-1,  :]  = (phi[-1, :] - phi[-2,  :]) / dx

        norm = np.sqrt(phi_x**2 + phi_y**2) + 1e-12
        nx = phi_x / norm
        ny = phi_y / norm

        # Velocity is prescribed on the marine front plus the ocean-side
        # cells directly adjacent to it. This gives advancing fronts a
        # non-zero velocity on phi > 0 cells without activating unrelated
        # positive LSF margins next to land/sentinel-negative cells.
        cf_ice = state.cf_mask.numpy().astype(bool)
        ocean = ocean_mask.astype(bool)
        cf_ocean = np.zeros_like(cf_ice, dtype=bool)
        cf_ocean[1:,  :] |= cf_ice[:-1, :] & ocean[1:,  :]
        cf_ocean[:-1, :] |= cf_ice[1:,  :] & ocean[:-1, :]
        cf_ocean[:, 1:]  |= cf_ice[:, :-1] & ocean[:, 1:]
        cf_ocean[:, :-1] |= cf_ice[:, 1:]  & ocean[:, :-1]
        front = (cf_ice | cf_ocean) & ~land_mask
        u[:] = 0.0
        v[:] = 0.0
        u[front] = float(test_v) * nx[front]
        v[front] = float(test_v) * ny[front]
    #u[land_mask] = 0.0
    #v[land_mask] = 0.0

    # Extension velocity (Adalsteinsson-Sethian): extend the front velocity
    # outward along level-set normals so that grad V . grad phi = 0. Keeps phi
    # a true SDF under advection. Composes with test_front_velocity above:
    # whatever V is at the front gets propagated into the band.
    if bool(getattr(lsf_cfg, "use_extension_velocity", False)):
        band_width = getattr(lsf_cfg, "extvel_band_width", None)
        if band_width is not None:
            band_width = float(band_width)
        u, v = _extension_velocity(u, v, phi, float(lsf_cfg.spat),
                                   band_width=band_width,
                                   land_mask=land_mask)
    imax, jmax = phi.shape
    dx         = float(lsf_cfg.spat)

    # Advance the LSF over the time that has actually elapsed since the
    # last LSF call. With level_set_update_freq=0 this equals state.dt so
    # the LSF moves in lockstep with iceflow / thk; with a larger gating
    # value it equals the gating interval (plus tiny overshoot).
    # Sub-step inside this call for stability (target dt_sub = lsf_cfg.tist).
    dt_sub  = float(lsf_cfg.tist)
    n_sub   = max(1, int(np.ceil(elapsed / dt_sub)))
    dt_eff  = elapsed / n_sub

    MASK  = (phi < 0).astype(np.float64)            # used by mismip BC branch
    nodes = int(state._lsf_VM.sum())

    # Lateral outflow BC for the non-mismip path: the rim is frozen by VM, so
    # extrapolate the interior onto it after each advection sub-step. Land and
    # marine-confined terrestrial rim cells keep their sentinel value.
    mismip = int(lsf_cfg.mismip)
    rim_keep = None
    if mismip == 0:
        rim_keep = land_mask.astype(bool)
        if state._lsf_marine_terr is not None:
            rim_keep = rim_keep | state._lsf_marine_terr

    phi_old = phi.copy()

    for _ in range(n_sub):
        phi = LSFfunction(phi, cfg, dt_eff, u, v,
                          state._lsf_node, nodes,
                          state._lsf_VM, MASK)
        if rim_keep is not None:
            phi = _apply_rim_outflow(phi, rim_keep)

    # --- Calving retreat (rate-faithful; option 1) -----------------------------
    # Move the marine front inward by CR*elapsed. phi is a signed-distance field
    # (|grad phi|=1, restored each step by the reinit), so adding d>=0 shifts the
    # zero contour into the ice by exactly d metres -> retreat distance = calving
    # rate * time. CR (m/yr) lives on the front (cf_mask); give each cell the CR
    # of its NEAREST front cell (0 where that segment is not calving) so the
    # retreat follows the local rate and respects laterality.
    #
    # LEGACY ONLY (front_velocity_source: uvelsurf_plus_cr_shift). Two defects,
    # kept only so the old behaviour can be reproduced:
    #   - cr_ext has NO distance limit: distance_transform_edt hands every cell
    #     its nearest front cell's CR, so ice margins tens of km from any water
    #     get the full calving rate (measured: a margin 24 km inland retreating
    #     at the front's CR). cr_ext[land_mask]=0 only spares BARE land; the
    #     terrestrial ice margin is OMASK=-1 and keeps the full rate.
    #   - This was masked while land carried a -land_value sentinel (phi stayed
    #     deeply negative under the shift, so no contour moved). With the level
    #     set now spanning the domain, every ice margin is a real zero contour
    #     and the shift retreats the whole outline.
    # The cxcal path has neither problem: CR enters through c_eff = u_ice-CR*n
    # on cf_mask only.
    if legacy_cr_shift and hasattr(state, "cf_mask"):
        front_all = state.cf_mask.numpy() > 0
        # synthetic_cr: constant prescribed calving rate (m/yr) applied on the
        # whole marine front, bypassing the calving law and cr_max. Used to
        # isolate / validate the level-set retreat machinery (e.g. a uniform
        # 200 m/yr retreat) independent of the eigen calving physics.
        syn_cr = getattr(lsf_cfg, "synthetic_cr", None)
        if syn_cr is not None:
            cr = np.where(front_all, float(syn_cr), 0.0)
        elif hasattr(state, "CR"):
            cr = state.CR.numpy().astype(np.float64)
        else:
            cr = np.zeros_like(phi)
        if front_all.any() and (cr > 0.0).any():
            _, (ii, jj) = distance_transform_edt(~front_all, return_indices=True)
            cr_ext = cr[ii, jj]               # nearest front cell's CR (m/yr)
            cr_ext[land_mask] = 0.0           # never calve land / sentinels
            phi = phi + cr_ext * elapsed      # retreat = CR * elapsed (metres)
            if rim_keep is not None:
                phi = _apply_rim_outflow(phi, rim_keep)

    # Drop free-floating ice islands (calved fragments / numeric debris not
    # connected to the main glacier). Flip them to ocean BEFORE crossing
    # detection so became_ocean fires and their thk is cleared below.
    if bool(getattr(lsf_cfg, "remove_ice_islands", True)):
        _topg = state.topg.numpy() if hasattr(state.topg, "numpy") else np.asarray(state.topg)
        _marine = _topg <= float(getattr(state, "_lsf_sea_level", 0.0))
        phi, _islands = _remove_ice_islands(phi, land_mask, dx, marine_mask=_marine)
        if _islands.any():
            (state.logger.info if hasattr(state, "logger") else print)(
                f"LSF: removed {int(_islands.sum())} ice-island cell(s)")

    # IMPORTANT ordering: crossings must be detected on the *advected* phi
    # BEFORE re-initialization. The reinit re-anchors the zero contour to
    # the marine front computed from the current ice/ocean masks; if it
    # runs first it overwrites the advected phi and the crossing detection
    # sees no movement. So:
    #   1. detect crossings on (phi_old, phi_advected)
    #   2. update thk / usurf, refresh OMASK / masks
    #   3. THEN reinit using the freshly-updated masks
    became_ice   = (phi_old > 0) & (phi <= 0)
    became_ocean = (phi_old <= 0) & (phi > 0)
    if hasattr(state, "logger"):
        state.logger.info(
            f"LSF crossings: became_ice={int(became_ice.sum())} "
            f"became_ocean={int(became_ocean.sum())}"
        )
    else:
        print(f"LSF crossings: became_ice={int(became_ice.sum())} "
              f"became_ocean={int(became_ocean.sum())}")

    # Publish the advected phi to state BEFORE any _refresh_omask call.
    # _refresh_omask reads state.LSF; if we leave the old phi there, the
    # OMASK/cf_mask refresh will see no movement and the front will appear
    # frozen even though the local `phi` has advanced.
    state.LSF.assign(phi.astype(np.float32))

    if bool(lsf_cfg.apply_to_thk):
        min_thk = float(getattr(lsf_cfg, "min_thk", 1.0))
        ratio_density = 0.893
        try:
            ratio_density = float(cfg.processes.thk.ratio_density)
        except Exception:
            pass
        thk_new = _update_thk_from_lsf(state, phi_old, phi, u, v, min_thk=min_thk,
                                        ratio_density=ratio_density)

        # Refresh masks first (using the just-published advected LSF), then
        # force thk to agree with OMASK: ice exists only where OMASK == -1.
        # This covers every non-ice cell, not just freshly-flipped ones --
        # iceflow and the thk module refill retreated cells between LSF
        # updates, and previously only OMASK == +1 (ocean) was cleared, so ice
        # accumulated unchecked on OMASK == 0 (bare land).
        _refresh_omask(state)
        thk_new[state.OMASK.numpy() != -1] = 0.0

        thk_tf = tf.constant(thk_new.astype(state.thk.dtype.as_numpy_dtype))
        if isinstance(state.thk, tf.Variable):
            state.thk.assign(thk_tf)
        else:
            state.thk = thk_tf
        if hasattr(state, "usurf") and hasattr(state, "topg"):
            topg_np  = state.topg.numpy().astype(np.float64)
            lsurf_np = np.maximum(topg_np, -ratio_density * thk_new)
            usurf_np = (lsurf_np + thk_new).astype(np.float32)
            if isinstance(state.usurf, tf.Variable):
                state.usurf.assign(tf.constant(usurf_np))
            else:
                state.usurf = tf.constant(usurf_np)

    # ── Reinitialisation ─────────────────────────────────────────────────
    if bool(getattr(lsf_cfg, "reinit_pde", False)):
        # Iterative PDE reinit in pseudo-time. Triggered on a prescribed
        # PHYSICAL-time interval (reinit_interval, yr), decoupled from the
        # advection cadence. Operates on the freshly-advected `phi` so the
        # sub-grid zero contour is preserved (Russo-Smereka), unlike the EDT
        # path which re-anchors to the cell-quantised sign mask.
        interval = float(getattr(lsf_cfg, "reinit_interval", 0.0))
        t_now    = float(state.t.numpy())
        if not hasattr(state, "_lsf_tlast_reinit"):
            state._lsf_tlast_reinit = t_now
        due = (interval <= 0.0) or (t_now - state._lsf_tlast_reinit >= interval - 1e-9)
        # Only reinit when a real interface exists (both signs present). During
        # spin-up the field is all-ice (all negative) with no zero contour, and
        # reinitialising a flat field just ramps it toward -inf.
        has_front = bool((phi > 0).any() and (phi <= 0).any())
        if due and has_front:
            dtau = float(getattr(lsf_cfg, "reinit_dtau", 0.5 * dx))
            n_it = int(getattr(lsf_cfg, "reinit_iters", 20))
            if dtau > 0.5 * dx:
                msg = (f"LSF: reinit_dtau={dtau} m exceeds the 0.5*dx={0.5*dx} m "
                       f"stability limit of the first-order reinit scheme.")
                (state.logger.warning if hasattr(state, "logger") else print)(msg)
            phi = _reinit_pde(phi, dx, dtau, n_it)
            state.LSF.assign(phi.astype(np.float32))
            state._lsf_tlast_reinit = t_now
    else:
        # Legacy: EDT/FMM reinit every `reinit_freq` LSF updates.
        state._lsf_reinit_counter += 1
        reinit_every = int(lsf_cfg.reinit_freq)
        if reinit_every > 0 and state._lsf_reinit_counter % reinit_every == 0:
            # Reinit the CONTINUOUS phi, never re-derive it from the cell mask.
            # A mask-derived SDF can only place the zero contour on a cell
            # boundary, so with reinit_freq=1 it quantises the front every step:
            # any displacement below dx/2 (100 m here) is snapped away before it
            # can accumulate, and a front moving < 100 m/yr sits still forever.
            # Both of these preserve sign(phi) -- and therefore ice extent and
            # OMASK -- while restoring |grad phi| = 1 and the sub-cell front
            # position.
            if bool(getattr(lsf_cfg, "subcell_reinit", False)):
                phi = signed_distance_fmm(phi, dx)
            else:
                phi = _signed_distance_subcell(phi, dx)
            state.LSF.assign(phi.astype(np.float32))

    state.tlast_lsf.assign(state.t)


def finalize(cfg, state):
    # End-of-run cleanup: wherever OMASK is 0 (land) or +1 (ocean), force the
    # ice thickness and the velocity field to zero. OMASK == -1 (ice) cells are
    # left untouched. This guarantees the final saved state has no ice / flow
    # outside the level-set ice body.
    if not hasattr(state, "OMASK"):
        return

    omask_np = state.OMASK.numpy() if hasattr(state.OMASK, "numpy") \
        else np.asarray(state.OMASK)
    clear = (np.rint(omask_np).astype(np.int8) == 0) | \
            (np.rint(omask_np).astype(np.int8) == 1)
    if not clear.any():
        return

    def _zero_where(name):
        if not hasattr(state, name):
            return
        var = getattr(state, name)
        arr = var.numpy() if hasattr(var, "numpy") else np.asarray(var)
        # `clear` is a 2D (ny, nx) mask, but velocity fields may be 3D
        # (Nz, ny, nx). Only touch fields whose trailing dims match the mask,
        # and broadcast it across any leading (vertical) axes. Preserve dtype.
        if arr.ndim < clear.ndim or arr.shape[-clear.ndim:] != clear.shape:
            return
        arr = np.where(clear, arr.dtype.type(0), arr)
        if isinstance(var, tf.Variable):
            var.assign(arr.astype(var.dtype.as_numpy_dtype))
        else:
            setattr(state, name, tf.constant(arr.astype(arr.dtype)))

    # Thickness.
    _zero_where("thk")
    # Velocity components (whichever the run carries).
    for _vname in ("uvelsurf", "vvelsurf", "ubar", "vbar",
                   "uvelbase", "vvelbase", "U", "V"):
        _zero_where(_vname)

    # Keep surface elevation consistent where ice was removed.
    if hasattr(state, "usurf") and hasattr(state, "topg"):
        topg_np = state.topg.numpy() if hasattr(state.topg, "numpy") \
            else np.asarray(state.topg)
        usurf = state.usurf.numpy() if hasattr(state.usurf, "numpy") \
            else np.asarray(state.usurf)
        usurf = usurf.copy()
        usurf[clear] = topg_np[clear]
        if isinstance(state.usurf, tf.Variable):
            state.usurf.assign(usurf.astype(state.usurf.dtype.as_numpy_dtype))
        else:
            state.usurf = tf.constant(usurf.astype(np.float32))