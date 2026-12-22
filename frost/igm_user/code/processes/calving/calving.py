import numpy as np
import tensorflow as tf
import time


def _smooth_ice(field, ice_b, n_pass):
    """Box-smooth `field` over ice cells only (4-neighbour Jacobi), leaving
    ocean/land cells untouched so boundary/shear-margin zeros are not smeared
    into the ice. Used by the `clean_strain` option (option 4) to reduce the
    over-compressive bias in the cross-flow strain rate at a ragged front."""
    icef = tf.cast(ice_b, field.dtype)
    f = field
    for _ in range(int(max(0, n_pass))):
        num = icef * f
        den = icef
        for axis in (0, 1):
            for sh in (1, -1):
                num = num + tf.roll(icef * f, sh, axis=axis)
                den = den + tf.roll(icef, sh, axis=axis)
        f = tf.where(ice_b, num / tf.maximum(den, tf.ones_like(den)), field)
    return f


# Default config values (override via cfg.processes.calving in YAML):
#   calving_update_freq : float  [yr]       update interval          (default 1.0)
#   calK                : float  [m/yr/yr⁻¹] eigen calving coefficient (default 1.4e3)
#   lambda_c            : float  [yr⁻¹]     principal strain threshold (default 0.0)
#   caldx               : float  [m]         grid spacing — must equal LSF.spat  (default 1000.0)


def initialize(cfg, state):
    shape = state.topg.shape
    zeros = lambda: tf.Variable(tf.zeros(shape, dtype=tf.float32))

    state.TSR = zeros()
    state.LSR = zeros()
    state.EXY = zeros()
    state.CR = zeros()

    state.cxcal = zeros()
    state.cycal = zeros()
    state.VTYcx = zeros()
    state.VTYcy = zeros()

    state.tlast_cxcal = tf.Variable(-1.0e30, dtype=tf.float32)
    state.tcomp_cxcal = []


def update(cfg, state):

    if (state.t - state.tlast_cxcal) <  cfg.processes.calving.calving_update_freq:
        return

    if hasattr(state, "logger"):
        state.logger.info(
            "Eigen calving update at time: %.2f" % state.t.numpy()
        )

    start_time = time.time()
    dtype = state.uvelsurf.dtype  


    phi = tf.cast(state.LSF, dtype)
    u_ice = tf.cast(state.uvelsurf, dtype)
    v_ice = tf.cast(state.vvelsurf, dtype)

    dx = tf.cast( cfg.processes.calving.caldx, dtype)
    two = tf.cast(2.0, dtype)

    # Time-varying calving coefficient. calK_schedule is a piecewise-constant
    # schedule [[t0, K0], [t1, K1], ...]; at the current time we use the K whose
    # t is the largest <= state.t (so K is constant on [t_i, t_{i+1})). Lets the
    # calving strength change between periods (e.g. a weak 2000-2013 phase and a
    # strong 2013-2024 phase) to match observed front migration. Falls back to
    # the scalar calK when no schedule is given.
    calK_scalar = getattr(cfg.processes.calving, "calK", None)
    calK_val = None if calK_scalar is None else float(calK_scalar)

    calK_sched = getattr(cfg.processes.calving, "calK_schedule", None)
    if calK_sched is not None:
        t_now = float(state.t.numpy())
        for row in calK_sched:
            if t_now >= float(row[0]):
                calK_val = float(row[1])
        if calK_val is None:
            # Before the first scheduled t, with no scalar calK to fall back on.
            calK_val = float(calK_sched[0][1])

    if calK_val is None:
        raise ValueError(
            "❌ <cfg.processes.calving> defines neither calK nor calK_schedule."
        )
    print("calving: t = %.2f yr | calK = %s | law = %s"
          % (float(state.t.numpy()), calK_val,
             str(getattr(cfg.processes.calving, "calving_law", "max_strain")).lower()))
    calK = tf.cast(calK_val, dtype)
    lambda_c = tf.cast( cfg.processes.calving.lambda_c, dtype)

    # Ice mask (bool) is needed so strain-rate stencils don't read the
    # iceflow's zero velocity in ocean / land cells. A centred difference
    # that crosses the ice/ocean interface has a phantom u=0 on one side,
    # which biases ε_xx negative at most cf cells and silences Eigen
    # calving. We compute one-sided derivatives at the ice boundary:
    #   centred (j-1, j+1 both ice):     (u[j+1] - u[j-1]) / (2 dx)
    #   forward (only j+1 ice):          (u[j+1] - u[j])   / dx
    #   backward (only j-1 ice):         (u[j]   - u[j-1]) / dx
    if hasattr(state, "ice_mask"):
        ice_b = tf.cast(state.ice_mask, tf.bool)
    else:
        ice_b = state.thk > 0

    # Option 4: optionally clean the velocity field before differencing so the
    # cross-flow strain rate λ- is not biased over-compressive by shear-margin
    # and ragged-boundary noise. Smooths u,v over ice cells only. Composable
    # with any calving_law.
    if bool(getattr(cfg.processes.calving, "clean_strain", False)):
        npass = int(getattr(cfg.processes.calving, "strain_smooth_passes", 2))
        u_ice = _smooth_ice(u_ice, ice_b, npass)
        v_ice = _smooth_ice(v_ice, ice_b, npass)

    def _grad_axis(field, axis):
        f_plus  = tf.roll(field, -1, axis=axis)
        f_minus = tf.roll(field,  1, axis=axis)
        ice_plus  = tf.roll(ice_b, -1, axis=axis)
        ice_minus = tf.roll(ice_b,  1, axis=axis)
        centred  = (f_plus  - f_minus) / (two * dx)
        forward  = (f_plus  - field)   / dx
        backward = (field   - f_minus) / dx
        zero_grad = tf.zeros_like(field)
        grad = tf.where(ice_plus & ice_minus, centred,
               tf.where(ice_plus & ~ice_minus, forward,
               tf.where(~ice_plus & ice_minus, backward, zero_grad)))
        return grad

    exx = _grad_axis(u_ice, axis=1)   # ∂u/∂x
    eyy = _grad_axis(v_ice, axis=0)   # ∂v/∂y
    duy = _grad_axis(u_ice, axis=0)   # ∂u/∂y
    dvx = _grad_axis(v_ice, axis=1)   # ∂v/∂x
    exy = 0.5 * (duy + dvx)

    state.TSR.assign(exx)
    state.LSR.assign(eyy)
    state.EXY.assign(exy)

    # Principal strain rates (eigenvalues of the 2x2 horizontal strain-rate tensor).
    # disc = (exx-eyy)^2/4 + exy^2 ≥ 0  always; λ± = (exx+eyy)/2 ± √disc
    half_tr = 0.5 * (exx + eyy)
    disc    = tf.sqrt(tf.maximum(tf.zeros_like(exx),
                                 0.25 * (exx - eyy)**2 + exy**2))
    lambda_plus  = half_tr + disc      # larger eigenvalue
    lambda_minus = half_tr - disc      # smaller eigenvalue

    # Calving-law selector (configured via cfg.processes.calving.calving_law).
    # Eigen calving requires biaxial extension; on most laterally-confined
    # marine glaciers λ-<0 along the front so Eigen is silent. The
    # max_strain laws fire under uniaxial extension and are the practical
    # default for fjord glaciers.
    zero = tf.zeros_like(lambda_plus)
    law = str(getattr(cfg.processes.calving, "calving_law", "max_strain")).lower()
    if law == "eigen":
        lp_pos = tf.maximum(zero, lambda_plus)
        lm_pos = tf.maximum(zero, lambda_minus - lambda_c)
        CR = calK * lp_pos * lm_pos
    elif law == "eigen_absmin":
        # Option 2: replace the tensile gate on λ- with |λ-|. Lateral
        # confinement (λ- < 0) concentrates stress and drives calving just like
        # spreading does, so the bilinear product fires across the whole
        # confined front and STRENGTHENS as confinement increases — the
        # opposite of the eigen failure mode. Departs from Levermann's biaxial
        # derivation; "eigen-flavoured" rather than strict eigen.
        lp_pos = tf.maximum(zero, lambda_plus - lambda_c)
        CR = calK * lp_pos * tf.abs(lambda_minus)
    elif law == "eigen_effective":
        # Option 3: λ+ times the effective strain rate ε_e =
        # sqrt(0.5(λ+^2 + λ-^2)), an always-positive deformation-magnitude
        # multiplier that never gates to zero in confinement while keeping the
        # principal-extension (λ+) emphasis.
        lp_pos = tf.maximum(zero, lambda_plus - lambda_c)
        eps_e  = tf.sqrt(0.5 * (lambda_plus**2 + lambda_minus**2))
        CR = calK * lp_pos * eps_e
    elif law == "max_strain":
        # c = K * (λ+ - λ_c)^2 when λ+ > λ_c, else 0   (quadratic in extension)
        lp_excess = tf.maximum(zero, lambda_plus - lambda_c)
        CR = calK * lp_excess * lp_excess
    elif law == "max_strain_lin":
        # c = K * max(0, λ+ - λ_c)                      (linear in extension)
        CR = calK * tf.maximum(zero, lambda_plus - lambda_c)
    else:
        raise ValueError(
            f"Unknown calving_law={law!r}. Use 'eigen', 'max_strain', "
            f"or 'max_strain_lin'."
        )

    # Restrict calving rate to the marine calving front (ice cells with an
    # ocean 4-neighbour). Without this, CR is non-zero anywhere flow is
    # biaxially extensional - including deep inside the glacier - and would
    # perturb LSF advection where there is no front.
    if hasattr(state, "ice_mask") and hasattr(state, "ocean_mask"):
        ice_b   = tf.cast(state.ice_mask,   tf.bool)
        ocean_b = tf.cast(state.ocean_mask, tf.bool)
    else:
        ice_b   = state.thk > 0
        ocean_b = state.thk <= 0
    cf  = tf.zeros_like(ice_b)
    cf  = cf | (tf.pad(ice_b[1:,:],  [[0,1],[0,0]]) & tf.pad(ocean_b[:-1,:], [[1,0],[0,0]]))
    cf  = cf | (tf.pad(ice_b[:-1,:], [[1,0],[0,0]]) & tf.pad(ocean_b[1:,:],  [[0,1],[0,0]]))
    cf  = cf | (tf.pad(ice_b[:,1:],  [[0,0],[0,1]]) & tf.pad(ocean_b[:,:-1], [[0,0],[1,0]]))
    cf  = cf | (tf.pad(ice_b[:,:-1], [[0,0],[1,0]]) & tf.pad(ocean_b[:,1:],  [[0,0],[0,1]]))
    CR  = CR * tf.cast(cf, dtype)

    # Physical cap on the calving rate. The eigen-family laws (a product of
    # strain rates times calK) can spike to tens of km/yr on isolated front
    # cells, which is unphysical and breaks the LSF advection (the front is
    # shoved many cells per sub-step, overshoots, and the response to calK
    # becomes erratic / non-monotonic). Clamping CR to a physical maximum
    # (cr_max, m/yr; real tidewater calving tops out at a few km/yr) keeps the
    # advection stable so each period's front responds monotonically to its own
    # calK. cr_max <= 0 disables the cap.
    cr_max = float(getattr(cfg.processes.calving, "cr_max", 0.0))
    if cr_max > 0.0:
        CR = tf.minimum(CR, tf.cast(cr_max, dtype))

    state.CR.assign(CR)

    # Level-set normals from φ (use LSF grid spacing, not caldx).
    lsf_dx = tf.cast(cfg.processes.LSF.spat, dtype)
    phi_x  = (tf.roll(phi, -1, axis=1) - tf.roll(phi, 1, axis=1)) / (two * lsf_dx)
    phi_y  = (tf.roll(phi, -1, axis=0) - tf.roll(phi, 1, axis=0)) / (two * lsf_dx)
    grad_phi = tf.sqrt(phi_x**2 + phi_y**2 + tf.cast(1e-12, dtype))
    nx = phi_x / grad_phi
    ny = phi_y / grad_phi

    # LSF advection velocity (kinematic):
    #   c_eff = u_ice − CR · n̂
    # CR is the calving speed in m/yr; n̂ is the outward unit normal (from ice
    # to ocean), so subtracting CR·n̂ pulls the front backwards (retreat).
    cxcal = u_ice - CR * nx
    cycal = v_ice - CR * ny

    # Confine the level-set advection velocity to the calving front itself:
    # non-zero on cf_mask == 1, exactly zero everywhere else. `cf` is the same
    # marine-front mask CR was restricted to above.
    #
    # This previously masked by ice (thk > 0), which left c_eff = u_ice on every
    # ice cell in the domain -- so the level set was advected by the full flow
    # field, and the ice margin was dragged along thousands of cells away from
    # any water (CR was measured reaching a margin 24 km from the front).
    cf_f  = tf.cast(cf, dtype)
    cxcal = cxcal * cf_f
    cycal = cycal * cf_f

    state.cxcal.assign(cxcal)
    state.cycal.assign(cycal)

    state.VTYcx = tf.identity(cxcal)
    state.VTYcy = tf.identity(cycal)

    state.tcomp_cxcal.append(time.time() - start_time)
    state.tlast_cxcal.assign(state.t)


def finalize(cfg, state):
    pass

