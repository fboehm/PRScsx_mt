#!/usr/bin/env python

"""
Markov Chain Monte Carlo (MCMC) sampler for multi-trait, cross-population polygenic prediction
with continuous shrinkage (CS) priors — PRS-CSx-MT.

Extends PRS-CSx by adding trait-specific shrinkage modulators psi_trait on top of the shared
local shrinkage psi, with optional sample overlap correction between traits.

When n_trait=1, this reduces exactly to the original PRS-CSx MCMC sampler.

"""


import numpy as np
from scipy import linalg
from scipy.stats import invwishart
from scipy.special import gammainc, gammaln
from numpy import random
import gigrnd


# Support for log(lambda_t) in the learned-rate update; keeps gammainc() away from underflow.
_LOGLAM_MIN, _LOGLAM_MAX = np.log(1e-6), np.log(1e6)


def _log_post_loglam(eta, alpha, M, S, c, d):
    """
    Log full conditional of eta = log(lambda_t), up to a constant, including the Jacobian.

    psi_trait[j,t] ~ Gamma(alpha, lambda_t) truncated to (0,1], whose density is
    lambda^alpha x^(alpha-1) exp(-lambda x) / lower_gamma(alpha, lambda); lambda_t ~ Gamma(c, d).
    Depends on the psi_trait draws only through M (count) and S (sum).
    """
    if not (_LOGLAM_MIN < eta < _LOGLAM_MAX):
        return -np.inf
    lam = np.exp(eta)
    log_lower_gamma = np.log(gammainc(alpha, lam)) + gammaln(alpha)
    return (c + M*alpha)*eta - lam*(d + S) - M*log_lower_gamma


def _slice_1d(x0, logf, w=1.0, max_steps=50):
    """Univariate slice sampler with stepping out and shrinkage (Neal 2003)."""
    y = logf(x0) + np.log(random.rand())
    L = x0 - w*random.rand(); R = L + w
    for _ in range(max_steps):
        if logf(L) <= y:
            break
        L -= w
    for _ in range(max_steps):
        if logf(R) <= y:
            break
        R += w
    while True:
        x1 = L + (R - L)*random.rand()
        if logf(x1) > y:
            return x1
        if x1 < x0:
            L = x1
        else:
            R = x1


def _gig_trunc1_update(x0, p, psi, chi, tol=1e-10, max_iter=200):
    """
    One exact slice-sampling update of each element of x0 (all in (0,1]), targeting
    GIG(p, psi, chi) restricted to (0,1]: density ∝ x^(p-1) exp(-(psi*x + chi/x)/2).

    Works on y = log(x), where the target g(y) = p*y - (psi*e^y + chi*e^-y)/2 is strictly
    concave, so every slice {y <= 0 : g(y) > level} is an interval. Its endpoints are
    bracketed by vectorized bisection, and the new point is drawn uniformly on the bracket
    with the usual shrinkage step, which keeps the update exact. p may vary by element
    (via n_grp); psi > 0 and chi >= 0 are as in the untruncated GIG update.
    """
    p = np.broadcast_to(np.asarray(p, dtype=float), x0.shape)
    chi = np.asarray(chi, dtype=float)

    def g(y):
        with np.errstate(over='ignore', invalid='ignore'):
            v = p*y - 0.5*(psi*np.exp(y) + chi*np.exp(-y))
        return np.where(np.isnan(v), -np.inf, v)

    y0 = np.log(x0)
    level = g(y0) - random.exponential(size=x0.shape)     # y0 is always inside its slice

    # right end: 0 if the slice reaches the cap, else bisect on (y0, 0)
    R_out = np.zeros_like(y0)
    inside = g(R_out) > level
    lo, hi = y0.copy(), R_out.copy()
    for _ in range(max_iter):
        todo = ~inside & (hi - lo > tol)
        if not todo.any():
            break
        mid = 0.5*(lo + hi)
        up = g(mid) > level
        lo = np.where(todo & up, mid, lo)
        hi = np.where(todo & ~up, mid, hi)
    R_out = np.where(inside, 0.0, hi)

    # left end: step out (doubling) until outside the slice, then bisect
    step = np.ones_like(y0)
    L_out = y0 - step
    for _ in range(max_iter):
        need = g(L_out) > level
        if not need.any():
            break
        step = np.where(need, 2.0*step, step)
        L_out = np.where(need, y0 - step, L_out)
    lo, hi = L_out.copy(), y0.copy()
    for _ in range(max_iter):
        todo = hi - lo > tol
        if not todo.any():
            break
        mid = 0.5*(lo + hi)
        up = g(mid) > level
        hi = np.where(todo & up, mid, hi)
        lo = np.where(todo & ~up, mid, lo)
    L_out = lo

    # uniform draw on [L_out, R_out] with shrinkage (bracket is outside the slice by <= tol)
    y1 = y0.copy()
    todo = np.ones(y0.shape, dtype=bool)
    L, R = L_out, R_out
    for _ in range(max_iter):
        if not todo.any():
            break
        cand = L + (R - L)*random.rand(*y0.shape)
        ok = todo & (g(cand) > level)
        y1 = np.where(ok, cand, y1)
        shrink = todo & ~ok
        L = np.where(shrink & (cand < y0), cand, L)
        R = np.where(shrink & (cand >= y0), cand, R)
        todo = shrink
    return np.minimum(np.exp(y1), 1.0)


def _slice_vec(x0, logf, w=1.0, m=50, max_shrink=200):
    """
    Vectorized univariate slice sampler: one update of each element of x0 under the
    elementwise log density logf. Stepping out uses Neal's (2003) bounded scheme (at most m
    steps, split at random between the two sides), which is valid for any density; then the
    usual shrinkage step.
    """
    level = logf(x0) - random.exponential(size=x0.shape)
    L = x0 - w*random.rand(*x0.shape)
    R = L + w
    J = np.floor(m*random.rand(*x0.shape))
    K = (m - 1) - J
    act = (J > 0) & (logf(L) > level)
    while act.any():
        L = np.where(act, L - w, L); J = np.where(act, J - 1, J)
        act = (J > 0) & (logf(L) > level)
    act = (K > 0) & (logf(R) > level)
    while act.any():
        R = np.where(act, R + w, R); K = np.where(act, K - 1, K)
        act = (K > 0) & (logf(R) > level)
    x1 = x0.copy()
    todo = np.ones(x0.shape, dtype=bool)
    for _ in range(max_shrink):
        if not todo.any():
            break
        cand = L + (R - L)*random.rand(*x0.shape)
        ok = todo & (logf(cand) > level)
        x1 = np.where(ok, cand, x1)
        shrink = todo & ~ok
        L = np.where(shrink & (cand < x0), cand, L)
        R = np.where(shrink & (cand >= x0), cand, R)
        todo = shrink
    return x1


def _update_delta(delta, psi, phi, a, b, psi_cap):
    """
    delta_j | psi_j, phi. With psi_j ~ Gamma(a, delta_j) on (0,inf) ('clamp' as in PRS-CS, or
    'none') this is the conjugate Gamma(a+b, psi_j+phi) draw. With psi_j truncated to (0,1]
    ('truncate') the truncation constant lower_gamma(a, delta_j)/delta_j^a adds a factor
    1/P(a, delta_j) (P = regularized lower incomplete gamma), so delta_j is updated by a slice
    step on log(delta_j) instead.
    """
    if psi_cap != 'truncate':
        return random.gamma(a+b, 1.0/(psi+phi))
    rate = (psi + phi).ravel()

    def logf(eta):
        with np.errstate(over='ignore', under='ignore', divide='ignore'):
            d = np.exp(eta)
            v = (a + b)*eta - d*rate - np.log(gammainc(a, d))
        return np.where((eta > -50.0) & (eta < 50.0) & np.isfinite(v), v, -np.inf)

    eta = _slice_vec(np.log(delta.ravel()), logf)
    return np.exp(eta).reshape(delta.shape)


def _update_psi(psi, shape, delta, xx, psi_cap):
    """
    Shared psi_j | delta_j, effects: GIG(shape_j, 2*delta_j, xx_j). 'clamp' (PRS-CS) draws it
    untruncated and sets values above 1 to 1; 'none' leaves it untruncated; 'truncate'
    samples it restricted to (0,1] exactly. 'clamp' consumes the random stream exactly as
    the inline update it replaced, so default runs are bit-identical to 3fb1b99.
    """
    if psi_cap == 'truncate':
        return _gig_trunc1_update(psi[:, 0], shape, 2.0*delta[:, 0], xx[:, 0]).reshape(psi.shape)
    for jj in range(psi.shape[0]):
        while True:
            try:
                psi[jj] = gigrnd.gigrnd(shape[jj], 2.0*delta[jj, 0], xx[jj, 0])
            except:
                continue
            else:
                break
    if psi_cap == 'clamp':
        psi[psi>1] = 1.0
    return psi


def _safe_inv(R, jitter=1e-8):
    """Invert a (small) symmetric PD matrix, adding jitter if needed."""
    D = R.shape[0]
    try:
        return linalg.inv(R, check_finite=False)
    except Exception:
        return linalg.inv(R + jitter*np.eye(D), check_finite=False)


def _sample_corr(scatter, dof, nu0=None, psi0=None):
    """
    Parameter-expanded inverse-Wishart draw of a correlation matrix.

    Samples a covariance W ~ Inv-Wishart(nu0 + dof, psi0 + scatter), then rescales
    to a correlation matrix (Talhouk, Doucet & Murphy 2012). `scatter` is the
    D x D sum of outer products of the (psi-scaled) standardized effects.
    """
    D = scatter.shape[0]
    if nu0 is None:
        nu0 = D + 1.0
    if psi0 is None:
        psi0 = np.eye(D)
    post_df = nu0 + dof
    post_scale = psi0 + scatter
    post_scale = 0.5*(post_scale + post_scale.T)           # symmetrize
    if D == 1:
        return np.ones((1, 1))
    W = np.atleast_2d(invwishart.rvs(df=post_df, scale=post_scale))
    d = np.sqrt(np.clip(np.diag(W), 1e-12, None))
    R = W/np.outer(d, d)
    R = 0.5*(R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def _corr_logpost(R, scatter, dof, eta):
    """
    Log full conditional of a correlation matrix R, up to a constant:

        (eta - 1 - dof/2) log|R| - 0.5 tr(R^{-1} scatter)

    i.e. `dof` draws x_j ~ N(0, R) with sum_j x_j x_j' = scatter, under an
    LKJ(eta) prior (eta = 1 is uniform over correlation matrices). Returns
    -inf if R is not positive definite.
    """
    try:
        L = linalg.cholesky(R, lower=True, check_finite=False)
    except linalg.LinAlgError:
        return -np.inf
    logdet = 2.0*np.sum(np.log(np.diag(L)))
    Z = linalg.solve_triangular(L, scatter, lower=True, check_finite=False)
    tr = np.trace(linalg.solve_triangular(L, Z.T, lower=True, check_finite=False))
    return (eta - 1.0 - 0.5*dof)*logdet - 0.5*tr


def _sample_corr_exact(R, scatter, dof, eta=1.0, margin=1e-9):
    """
    One Gibbs sweep over the off-diagonal elements of a correlation matrix,
    targeting its exact full conditional (see _corr_logpost). Any dimension.

    Unlike _sample_corr, the diagonal is held at 1 throughout: nothing is drawn
    as a covariance and rescaled. That distinction matters whenever
    diag(scatter) != dof, i.e. whenever the model's scale is pinned elsewhere
    (here by the psi <= 1 bound). A rescaled covariance draw then returns the
    sample correlation of the scatter with no restoring force, and iterating it
    against the beta update drives |r| to the boundary.

    Each element r_tu is updated given the rest (Barnard, McCulloch & Meng
    2000): det R is quadratic in r_tu, so the values keeping R positive
    definite form an interval (lo, hi) found from three determinants, and r_tu
    is slice-sampled inside it with shrinkage (Neal 2003). No tuning constants.
    Cost per sweep is T(T-1)/2 elements x a handful of T x T Choleskys, so
    O(T^5) -- negligible next to the LD-block solves for any realistic T.

    Returns a new matrix; `R` is not modified.
    """
    D = R.shape[0]
    if D == 1:
        return np.ones((1, 1))
    R = R.copy()
    scatter = 0.5*(scatter + scatter.T)
    pairs = [(t, u) for t in range(D) for u in range(t+1, D)]
    for k in random.permutation(len(pairs)):
        t, u = pairs[k]
        x0 = R[t, u]

        def with_r(r):
            R[t, u] = r; R[u, t] = r
            return R

        # det R(r) = qa r^2 + qb r + qc, concave; PD iff r lies between its roots
        f0 = linalg.det(with_r(0.0)); f1 = linalg.det(with_r(1.0)); fm = linalg.det(with_r(-1.0))
        qc = f0; qa = 0.5*(f1 + fm) - f0; qb = 0.5*(f1 - fm)
        disc = qb*qb - 4.0*qa*qc
        if not (qa < 0.0 and disc > 0.0):
            with_r(x0)
            continue
        r1 = (-qb + np.sqrt(disc))/(2.0*qa); r2 = (-qb - np.sqrt(disc))/(2.0*qa)
        lo = max(min(r1, r2), -1.0) + margin; hi = min(max(r1, r2), 1.0) - margin
        if not (lo < x0 < hi):
            with_r(x0)
            continue

        y = _corr_logpost(with_r(x0), scatter, dof, eta) + np.log(random.rand())
        x1 = x0
        for _ in range(200):
            x1 = lo + (hi - lo)*random.rand()
            if _corr_logpost(with_r(x1), scatter, dof, eta) > y:
                break
            if x1 < x0:
                lo = x1
            else:
                hi = x1
        else:
            x1 = x0
        with_r(x1)
    return R


def _sample_sigma_mvcs(sigma0, shape, A, B, n_steps=3):
    """
    Draw the residual variance sigma_t from its exact full conditional under a
    correlated (mvcs) prior:

        p(sigma) ~ sigma^{-shape-1} exp(-A/sigma - B/sqrt(sigma)),   A > 0.

    With beta_jt = sqrt(sigma_t/n_t) alpha_jt and alpha_j ~ N(0, psi_j R), the
    prior quadratic form alpha_j' R^{-1} alpha_j / psi_j has a term in 1/sigma_t
    (the R^{-1}_tt diagonal, folded into A with the likelihood) AND a term in
    1/sqrt(sigma_t) (the cross-trait part, B). B is what the conjugate
    inverse-gamma update leaves out. It is typically negative and cancels most
    of the R^{-1}_tt term, which is of order 1/(1-r^2); dropping it inflates
    sigma by about that factor, and sigma then diverges geometrically once
    1-r^2 < p/(n+p).

    In v = sigma^{-1/2} the density is v^{2*shape-1} exp(-A v^2 - B v), a
    modified half-normal (Sun, Kong & Pal 2021): log-concave, so slice sampling
    in u = log v, with the width set from the curvature at the mode, moves
    almost independently in a few steps. Starts from the current value, so the
    update leaves the exact conditional invariant.
    """
    m = 2.0*shape
    v_mode = (-B + np.sqrt(B*B + 8.0*A*m))/(4.0*A)
    w = 3.0/np.sqrt(m + 2.0*A*v_mode*v_mode)

    def logf(u):
        v = np.exp(u)
        return m*u - A*v*v - B*v

    u = -0.5*np.log(sigma0)
    for _ in range(n_steps):
        u = _slice_1d(u, logf, w=w)
    return float(np.exp(-2.0*u))


def mcmc(a, b, phi, snp_dict, beta_mrg, frq_dict, idx_dict, n, ld_blk, blk_size,
         n_iter, n_burnin, thin, pop, chrom, out_dir, out_name, meta, write_pst, seed,
         n_trait=1, rho_e=None, lambda_psi=None, cross_trait='mult',
         alpha_psi=1.0, c_lam=1.0, d_lam=1.0, psi_trait_cap='truncate', psi_cap='clamp'):
    """
    Multi-trait MCMC sampler.

    Parameters
    ----------
    a, b : float
        Hyperparameters for the continuous shrinkage prior.
    phi : float or None
        Global shrinkage parameter. If None, estimated from data.
    snp_dict : dict
        Unified SNP information dictionary.
    beta_mrg : dict
        Marginal betas. Keyed by (pp, tt) for multi-trait or pp for single-trait.
    frq_dict : dict
        Allele frequencies. Keyed by (pp, tt) for multi-trait or pp for single-trait.
    idx_dict : dict
        SNP index mapping. Keyed by pp (shared across traits).
    n : dict or list
        GWAS sample sizes. Keyed by (pp, tt) for multi-trait or indexed by pp.
    ld_blk : dict
        LD blocks. Keyed by pp.
    blk_size : dict
        Block sizes. Keyed by pp.
    n_iter, n_burnin, thin : int
        MCMC iteration parameters.
    pop : list
        Population labels.
    chrom : int
        Chromosome number.
    out_dir, out_name : str
        Output directory and file name prefix.
    meta : str
        'TRUE' or 'FALSE' for meta-analysis.
    write_pst : str
        'TRUE' or 'FALSE' for writing posterior samples.
    seed : int or None
        Random seed.
    n_trait : int
        Number of traits (default 1 for backward compatibility).
    rho_e : dict or None
        Per-population error correlation matrices (n_trait x n_trait).
        Keyed by pp. Only used when n_trait > 1. None means no overlap.
    lambda_psi : float or None
        Rate of the prior on the trait-specific shrinkage modulators:
        psi_trait[j,t] ~ Gamma(alpha_psi, lambda_t) truncated to (0,1] (see psi_trait_cap).
        If None (default), a separate rate lambda_t is learned for each trait under a
        Gamma(c_lam, d_lam) hyperprior; a float fixes lambda_t to that value for all
        traits. Only used by cross_trait='mult'.
    alpha_psi : float
        Shape of the psi_trait prior (default 1.0, i.e. Exponential(lambda)). alpha_psi=0
        reproduces earlier versions of this sampler, whose implied 1/x prior is improper and
        over-shrinks when per-SNP signal is weak. Only used by cross_trait='mult'.
    c_lam, d_lam : float
        Shape and rate of the Gamma hyperprior on lambda_t when lambda_psi is None
        (default 1.0, 1.0).
    psi_trait_cap : str
        How psi_trait is kept in (0,1]. 'truncate' (default) samples its full conditional
        restricted to (0,1] exactly, matching the truncated prior that the lambda_t update
        assumes. 'clamp' draws from the untruncated conditional and sets values above 1
        to 1, as PRS-CS does for psi; this puts a point mass at 1, biases psi_trait upward,
        and drives a learned lambda_t toward 0. Only used by cross_trait='mult'.
    psi_cap : str
        Treatment of the shared local shrinkage psi_j ~ Gamma(a, delta_j) under
        cross_trait='mvcs'. 'clamp' (default) follows PRS-CS: draws above 1 are set to 1.
        'truncate' gives psi_j a prior truncated to (0,1], sampled exactly, with the delta_j
        update corrected for the truncation constant. 'none' leaves psi_j on (0, inf), the
        untruncated gamma-gamma prior. Experimental (branch exp/mvcs-psi-cap): a diagnostic
        for whether the cap drives mvcs's correlation overshoot at large GWAS N.
    cross_trait : str
        Cross-trait sharing scheme for multi-trait mode:
          'mult' : multiplicative scalar modulators psi * psi_trait (original;
                   sign-agnostic). Default.
          'mvcs' : multivariate continuous-shrinkage. Per-ancestry T x T signed
                   correlation matrix R_pop learned in-sampler; effects across
                   traits share the global-local scale psi_j jointly through R_pop.
                   Cross-ancestry borrowing remains via shared psi_j (as PRS-CSx).
          'kron' : separable Kronecker prior R = R_trait (X) R_anc. Signed
                   correlation across BOTH traits and ancestries; both factors
                   learned in-sampler. Ragged ancestry SNP sets handled by
                   presence-pattern caching + data augmentation.
        Note (mvcs): every update targets its exact full conditional. R_pop
        is drawn elementwise with unit diagonal (_sample_corr_exact, any
        number of traits, LKJ(1) prior) and sigma^2 from its non-conjugate
        conditional (_sample_sigma_mvcs). The one exception is the psi <= 1
        bound, still applied as a clamp as in PRS-CSx.
        Note (kron): NOT yet corrected. It still draws its correlation factors
        as rescaled inverse-Wishart covariances (_sample_corr) and updates
        sigma^2 without the cross-condition term -- the two defects that
        pinned mvcs's learned correlation at the boundary. Treat its output as
        unvalidated.
    """
    print('... MCMC ...')
    if n_trait > 1 and cross_trait == 'kron':
        print("WARNING: cross_trait='kron' still uses the rescaled inverse-Wishart "
              "correlation draw and the non-exact sigma update that were corrected "
              "for 'mvcs'; its learned correlations are unvalidated.")
    if n_trait > 1:
        print('... multi-trait mode: %d traits ...' % n_trait)

    if psi_cap not in ('clamp', 'truncate', 'none'):
        raise ValueError("psi_cap must be 'clamp', 'truncate' or 'none'")
    if psi_cap != 'clamp' and not (n_trait > 1 and cross_trait == 'mvcs'):
        raise ValueError("psi_cap other than 'clamp' is only implemented for cross_trait='mvcs'")

    # seed
    if seed != None:
        random.seed(seed)

    # derived stats
    n_pst = int((n_iter-n_burnin)/thin)
    n_pop = len(pop)
    p_tot = len(snp_dict['SNP'])

    # Per (pp, tt) derived quantities
    p = {}
    het = {}
    for pp in range(n_pop):
        if n_trait == 1:
            p[pp] = len(beta_mrg[pp])
            het[pp] = np.sqrt(2.0*frq_dict[pp]*(1.0-frq_dict[pp]))
        else:
            for tt in range(n_trait):
                p[(pp, tt)] = len(beta_mrg[(pp, tt)])
                het[(pp, tt)] = np.sqrt(2.0*frq_dict[(pp, tt)]*(1.0-frq_dict[(pp, tt)]))

    n_blk = {}
    blk_diag_idx = {}
    for pp in range(n_pop):
        n_blk[pp] = len(ld_blk[pp])
        blk_diag_idx[pp] = [np.arange(blk_size[pp][kk]) for kk in range(n_blk[pp])]

    # n_grp: count of populations each SNP appears in
    n_grp = np.zeros(p_tot)
    for jj in range(p_tot):
        for pp in range(n_pop):
            if jj in idx_dict[pp]:
                n_grp[jj] += 1

    # Get sample size helper
    def get_n(pp, tt=0):
        if n_trait == 1:
            return n[pp] if isinstance(n, (list, dict)) else n
        else:
            return n[(pp, tt)]

    def get_p(pp, tt=0):
        if n_trait == 1:
            return p[pp]
        else:
            return p[(pp, tt)]

    def get_het(pp, tt=0):
        if n_trait == 1:
            return het[pp]
        else:
            return het[(pp, tt)]

    def get_beta_mrg(pp, tt=0):
        if n_trait == 1:
            return beta_mrg[pp]
        else:
            return beta_mrg[(pp, tt)]

    # initialization
    beta = {}
    sigma = {}
    if n_trait == 1:
        for pp in range(n_pop):
            beta[pp] = np.zeros((p[pp], 1))
            sigma[pp] = 1.0
    else:
        for pp in range(n_pop):
            for tt in range(n_trait):
                beta[(pp, tt)] = np.zeros((p[(pp, tt)], 1))
                sigma[(pp, tt)] = 1.0

    psi = np.ones((p_tot, 1))
    delta = np.ones((p_tot, 1))        # current value needed by the truncated delta update

    # Trait-specific modulators (only when n_trait > 1 and cross_trait='mult')
    if n_trait > 1 and cross_trait == 'mult':
        psi_trait = np.ones((p_tot, n_trait))
        lambda_updt = lambda_psi is None
        lam = np.ones(n_trait) if lambda_updt else np.full(n_trait, float(lambda_psi))

    # Correlation matrices for the multivariate-CS / Kronecker priors
    if n_trait > 1 and cross_trait == 'mvcs':
        R_cross = {pp: np.eye(n_trait) for pp in range(n_pop)}        # per-ancestry T x T
        Rinv_cross = {pp: np.eye(n_trait) for pp in range(n_pop)}
        R_cross_est = {pp: np.zeros((n_trait, n_trait)) for pp in range(n_pop)}
    if n_trait > 1 and cross_trait == 'kron':
        R_trait = np.eye(n_trait)            # T x T cross-trait correlation
        R_anc = np.eye(n_pop)                # K x K cross-ancestry correlation
        R_trait_est = np.zeros((n_trait, n_trait))
        R_anc_est = np.zeros((n_pop, n_pop))
        # global standardized-effect buffer alpha_glob[g, pop, trait]; NaN where absent
        alpha_glob = np.full((p_tot, n_pop, n_trait), np.nan)
        # ancestry-presence pattern for each global SNP (which pops contain it)
        pop_sets = [set(int(g) for g in idx_dict[pp]) for pp in range(n_pop)]
        g2l = [{int(g): i for i, g in enumerate(idx_dict[pp])} for pp in range(n_pop)]
        present_pops = [tuple(pp for pp in range(n_pop) if g in pop_sets[pp])
                        for g in range(p_tot)]
        patterns = sorted(set(present_pops))
        # global indices grouped by pattern; and, per pop, local indices grouped by pattern
        pat_gidx = {P: np.array([g for g in range(p_tot) if present_pops[g] == P], dtype=int)
                    for P in patterns}
        pat_lidx = {(P, pp): np.array([g2l[pp][int(g)] for g in pat_gidx[P]], dtype=int)
                    for P in patterns for pp in P}

    if phi == None:
        phi = 1.0; phi_updt = True
    else:
        phi_updt = False

    # Posterior sample storage for meta-analysis
    if (write_pst == 'TRUE') and (meta == 'TRUE'):
        beta_pst = {}
        if n_trait == 1:
            for pp in range(n_pop):
                beta_pst[pp] = np.zeros((p[pp], n_pst))
        else:
            for pp in range(n_pop):
                for tt in range(n_trait):
                    beta_pst[(pp, tt)] = np.zeros((p[(pp, tt)], n_pst))

    # space allocation for posterior estimates
    beta_est = {}
    beta_sq_est = {}
    sigma_est = {}
    if n_trait == 1:
        for pp in range(n_pop):
            beta_est[pp] = np.zeros((p[pp], 1))
            beta_sq_est[pp] = np.zeros((p[pp], 1))
            sigma_est[pp] = 0.0
    else:
        for pp in range(n_pop):
            for tt in range(n_trait):
                beta_est[(pp, tt)] = np.zeros((p[(pp, tt)], 1))
                beta_sq_est[(pp, tt)] = np.zeros((p[(pp, tt)], 1))
                sigma_est[(pp, tt)] = 0.0

    psi_est = np.zeros((p_tot, 1))
    phi_est = 0.0
    if n_trait > 1 and cross_trait == 'mult':
        psi_trait_est = np.zeros((p_tot, n_trait))
        lam_est = np.zeros(n_trait)

    # MCMC
    qq = 0
    for itr in range(1, n_iter+1):
        if itr % 100 == 0:
            print('--- iter-' + str(itr) + ' ---')

        if n_trait == 1:
            # === SINGLE-TRAIT MODE: exact PRS-CSx logic ===
            for pp in range(n_pop):
                mm = 0; quad = 0.0
                psi_pp = psi[idx_dict[pp]]
                for kk in range(n_blk[pp]):
                    if blk_size[pp][kk] == 0:
                        continue
                    else:
                        idx_blk = range(mm, mm+blk_size[pp][kk])
                        didx = blk_diag_idx[pp][kk]
                        dinvt = ld_blk[pp][kk].copy()
                        dinvt[didx, didx] += 1.0/psi_pp[idx_blk].ravel()
                        dinvt_chol = linalg.cholesky(dinvt, overwrite_a=True, check_finite=False)
                        beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg[pp][idx_blk], trans='T', check_finite=False) \
                                   + np.sqrt(sigma[pp]/n[pp])*random.randn(blk_size[pp][kk], 1)
                        beta[pp][idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N', check_finite=False)
                        Cbeta = dinvt_chol @ beta[pp][idx_blk]
                        quad += np.dot(Cbeta.ravel(), Cbeta.ravel())
                        mm += blk_size[pp][kk]

                err = max(n[pp]/2.0*(1.0-2.0*sum(beta[pp]*beta_mrg[pp])+quad), n[pp]/2.0*sum(beta[pp]**2/psi_pp))
                sigma[pp] = 1.0/random.gamma((n[pp]+p[pp])/2.0, 1.0/err)

            # delta sampling
            delta = random.gamma(a+b, 1.0/(psi+phi))

            # psi (shared) sampling
            xx = np.zeros((p_tot, 1))
            for pp in range(n_pop):
                xx[idx_dict[pp]] += n[pp]*beta[pp]**2/sigma[pp]

            for jj in range(p_tot):
                while True:
                    try:
                        psi[jj] = gigrnd.gigrnd(a-0.5*n_grp[jj], 2.0*delta[jj,0], xx[jj,0])
                    except:
                        continue
                    else:
                        break
            psi[psi>1] = 1.0

            # phi (global) sampling
            if phi_updt == True:
                w = random.gamma(1.0, 1.0/(phi+1.0))
                phi = random.gamma(p_tot*b+0.5, 1.0/(delta.sum()+w))

            # posterior accumulation
            if (itr > n_burnin) and (itr % thin == 0):
                for pp in range(n_pop):
                    beta_est[pp] = beta_est[pp] + beta[pp]/n_pst
                    beta_sq_est[pp] = beta_sq_est[pp] + beta[pp]**2/n_pst
                    sigma_est[pp] = sigma_est[pp] + sigma[pp]/n_pst

                psi_est = psi_est + psi/n_pst
                phi_est = phi_est + phi/n_pst

                if (write_pst == 'TRUE') and (meta == 'TRUE'):
                    for pp in range(n_pop):
                        beta_pst[pp][:,[qq]] = beta[pp]
                    qq += 1

        else:
            # ===== MULTI-TRAIT MODE =====
            if cross_trait == 'mult':
                # Step 1: Beta sampling — loop over (pp, tt)
                for pp in range(n_pop):
                    for tt in range(n_trait):
                        mm = 0; quad = 0.0
                        psi_pp = psi[idx_dict[pp]]
                        psi_t = psi_trait[idx_dict[pp], tt:tt+1]
                        EFF_PSI_FLOOR = 1e-20
                        eff_psi_raw = psi_pp * psi_t
                        n_clipped = int(np.sum(eff_psi_raw < EFF_PSI_FLOOR))
                        if n_clipped > 0:
                            print('WARNING: %d SNPs hit eff_psi floor (%.1e) at iter %d, pop %s, trait %d'
                                  % (n_clipped, EFF_PSI_FLOOR, itr, pop[pp], tt))
                        eff_psi = np.maximum(eff_psi_raw, EFF_PSI_FLOOR)

                        n_kt = get_n(pp, tt)
                        p_kt = get_p(pp, tt)
                        sigma_kt = sigma[(pp, tt)]

                        # Compute adjusted marginal betas for sample overlap
                        beta_mrg_adj = get_beta_mrg(pp, tt).copy()
                        if rho_e is not None and tt > 0:
                            for tt_prev in range(tt):
                                rho_et = rho_e[pp][tt, tt_prev]
                                if rho_et != 0.0:
                                    beta_mrg_adj -= rho_et * beta[(pp, tt_prev)]

                        # Compute effective sigma for overlap correction
                        sigma_eff = sigma_kt
                        if rho_e is not None and tt > 0:
                            rho_sq_sum = 0.0
                            for tt_prev in range(tt):
                                rho_sq_sum += rho_e[pp][tt, tt_prev]**2
                            sigma_eff = sigma_kt * max(1.0 - rho_sq_sum, 0.01)

                        for kk in range(n_blk[pp]):
                            if blk_size[pp][kk] == 0:
                                continue
                            else:
                                idx_blk = range(mm, mm+blk_size[pp][kk])
                                didx = blk_diag_idx[pp][kk]
                                dinvt = ld_blk[pp][kk].copy()
                                dinvt[didx, didx] += 1.0/eff_psi[idx_blk].ravel()
                                dinvt_chol = linalg.cholesky(dinvt, overwrite_a=True, check_finite=False)
                                beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg_adj[idx_blk], trans='T', check_finite=False) \
                                           + np.sqrt(sigma_eff/n_kt)*random.randn(blk_size[pp][kk], 1)
                                beta[(pp, tt)][idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N', check_finite=False)
                                Cbeta = dinvt_chol @ beta[(pp, tt)][idx_blk]
                                quad += np.dot(Cbeta.ravel(), Cbeta.ravel())
                                mm += blk_size[pp][kk]

                        # Step 2: Sigma sampling per (pp, tt)
                        err = max(n_kt/2.0*(1.0-2.0*sum(beta[(pp, tt)]*get_beta_mrg(pp, tt))+quad),
                                  n_kt/2.0*sum(beta[(pp, tt)]**2/eff_psi))
                        sigma[(pp, tt)] = 1.0/random.gamma((n_kt+p_kt)/2.0, 1.0/err)

                # Step 3: Delta sampling
                delta = random.gamma(a+b, 1.0/(psi+phi))

                # Step 4: Psi (shared) sampling — accumulate across ALL pops AND traits
                xx = np.zeros((p_tot, 1))
                for pp in range(n_pop):
                    for tt in range(n_trait):
                        n_kt = get_n(pp, tt)
                        psi_t_inv = 1.0 / psi_trait[idx_dict[pp], tt:tt+1]
                        xx[idx_dict[pp]] += n_kt * beta[(pp, tt)]**2 / sigma[(pp, tt)] * psi_t_inv

                for jj in range(p_tot):
                    while True:
                        try:
                            psi[jj] = gigrnd.gigrnd(a-0.5*n_grp[jj]*n_trait, 2.0*delta[jj,0], xx[jj,0])
                        except:
                            continue
                        else:
                            break
                psi[psi>1] = 1.0

                # Step 5: Psi_trait sampling — per trait, accumulate across pops
                for tt in range(n_trait):
                    xx_trait = np.zeros((p_tot, 1))
                    for pp in range(n_pop):
                        n_kt = get_n(pp, tt)
                        psi_inv = 1.0 / psi[idx_dict[pp]]
                        xx_trait[idx_dict[pp]] += n_kt * beta[(pp, tt)]**2 / sigma[(pp, tt)] * psi_inv

                    if psi_trait_cap == 'truncate':
                        psi_trait[:, tt] = _gig_trunc1_update(psi_trait[:, tt], alpha_psi - 0.5*n_grp,
                                                              2.0*lam[tt], xx_trait[:, 0])
                    else:
                        for jj in range(p_tot):
                            while True:
                                try:
                                    psi_trait[jj, tt] = gigrnd.gigrnd(alpha_psi-0.5*n_grp[jj], 2.0*lam[tt], xx_trait[jj,0])
                                except:
                                    continue
                                else:
                                    break
                if psi_trait_cap == 'clamp':
                    psi_trait[psi_trait>1] = 1.0

                # Step 5b: per-trait rate lambda_t of the psi_trait prior (only if learned)
                if lambda_updt:
                    for tt in range(n_trait):
                        S_t = psi_trait[:, tt].sum()
                        logf = lambda e, S_t=S_t: _log_post_loglam(e, alpha_psi, p_tot, S_t, c_lam, d_lam)
                        lam[tt] = np.exp(_slice_1d(np.log(lam[tt]), logf))

                # Step 6: Phi (global) sampling
                if phi_updt == True:
                    w = random.gamma(1.0, 1.0/(phi+1.0))
                    phi = random.gamma(p_tot*b+0.5, 1.0/(delta.sum()+w))

            elif cross_trait == 'mvcs':
                # ---- multivariate-CS: per-ancestry T x T signed correlation R_pop ----
                # standardized-effect scale s_{pp,tt} = sqrt(sigma/n)
                s = {(pp, tt): np.sqrt(sigma[(pp, tt)]/get_n(pp, tt))
                     for pp in range(n_pop) for tt in range(n_trait)}

                # (a) update R_pop from its exact conditional, unit diagonal held.
                # Skipped while beta is still at its all-zero start: the scatter
                # is then 0 and the conditional is improper.
                for pp in range(n_pop):
                    psi_pp = psi[idx_dict[pp]]                                 # (p_pp,1)
                    A = np.hstack([beta[(pp, tt)]/s[(pp, tt)] for tt in range(n_trait)])  # (p_pp,T)
                    scat = (A/psi_pp).T @ A                                    # T x T scatter
                    if np.trace(scat) > 0.0:
                        R_cross[pp] = _sample_corr_exact(R_cross[pp], scat, dof=get_p(pp))
                    Rinv_cross[pp] = _safe_inv(R_cross[pp])

                # (b) trait-conditional Gibbs for beta, then per-trait sigma
                for pp in range(n_pop):
                    Rinv = Rinv_cross[pp]
                    psi_pp = psi[idx_dict[pp]]
                    for tt in range(n_trait):
                        n_kt = get_n(pp, tt); p_kt = get_p(pp, tt); sigma_kt = sigma[(pp, tt)]
                        s_t = s[(pp, tt)]
                        diag_add = Rinv[tt, tt]/psi_pp                          # (p_pp,1) precision addend
                        cross = np.zeros_like(psi_pp)
                        for uu in range(n_trait):
                            if uu == tt:
                                continue
                            cross += Rinv[tt, uu]*(beta[(pp, uu)]/s[(pp, uu)])
                        # signed conditional-mean contribution (canonical form)
                        beta_mrg_adj = get_beta_mrg(pp, tt).copy() - (s_t/psi_pp)*cross
                        sigma_eff = sigma_kt
                        if rho_e is not None and tt > 0:
                            for tt_prev in range(tt):
                                rho_et = rho_e[pp][tt, tt_prev]
                                if rho_et != 0.0:
                                    beta_mrg_adj -= rho_et*beta[(pp, tt_prev)]
                            rho_sq_sum = sum(rho_e[pp][tt, tp]**2 for tp in range(tt))
                            sigma_eff = sigma_kt*max(1.0 - rho_sq_sum, 0.01)
                        mm = 0; quad = 0.0
                        for kk in range(n_blk[pp]):
                            if blk_size[pp][kk] == 0:
                                continue
                            idx_blk = range(mm, mm+blk_size[pp][kk])
                            didx = blk_diag_idx[pp][kk]
                            dinvt = ld_blk[pp][kk].copy()
                            dinvt[didx, didx] += diag_add[idx_blk].ravel()
                            dinvt_chol = linalg.cholesky(dinvt, overwrite_a=True, check_finite=False)
                            beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg_adj[idx_blk], trans='T', check_finite=False) \
                                       + np.sqrt(sigma_eff/n_kt)*random.randn(blk_size[pp][kk], 1)
                            beta[(pp, tt)][idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N', check_finite=False)
                            Cbeta = dinvt_chol @ beta[(pp, tt)][idx_blk]
                            quad += np.dot(Cbeta.ravel(), Cbeta.ravel())
                            mm += blk_size[pp][kk]
                        # sigma: exact conditional, sigma^{-(n+p)/2-1} exp(-A/sigma - B/sqrt(sigma)).
                        # `quad` = beta'(D + Rinv_tt/psi)beta already holds the likelihood
                        # quadratic plus the Rinv_tt part of the prior; B is the cross-trait
                        # part (see _sample_sigma_mvcs). As in PRS-CSx, the likelihood
                        # residual is floored at 0, since a mismatched LD reference can
                        # drive 1 - 2 beta'beta_mrg + beta'D beta negative.
                        prior_tt = Rinv[tt, tt]*float(np.sum(beta[(pp, tt)]**2/psi_pp))
                        resid = 1.0 - 2.0*float(np.sum(beta[(pp, tt)]*get_beta_mrg(pp, tt))) + float(quad) - prior_tt
                        A_sig = n_kt/2.0*(max(resid, 0.0) + prior_tt)
                        B_sig = np.sqrt(n_kt)*float(np.sum(beta[(pp, tt)]*cross/psi_pp))
                        sigma[(pp, tt)] = _sample_sigma_mvcs(sigma[(pp, tt)], (n_kt+p_kt)/2.0, A_sig, B_sig)
                        # later traits' conditionals see alpha_t = beta_t/s_t at the new sigma_t
                        s[(pp, tt)] = np.sqrt(sigma[(pp, tt)]/n_kt)

                # (c) delta, shared psi (GIG with q_j = alpha^T Rinv alpha), phi
                delta = _update_delta(delta, psi, phi, a, b, psi_cap)
                xx = np.zeros((p_tot, 1))
                for pp in range(n_pop):
                    Rinv = Rinv_cross[pp]
                    A = np.hstack([beta[(pp, tt)]/np.sqrt(sigma[(pp, tt)]/get_n(pp, tt))
                                   for tt in range(n_trait)])
                    q = np.einsum('it,tu,iu->i', A, Rinv, A)
                    xx[idx_dict[pp]] += q.reshape(-1, 1)
                psi = _update_psi(psi, a-0.5*n_grp*n_trait, delta, xx, psi_cap)
                if phi_updt == True:
                    w = random.gamma(1.0, 1.0/(phi+1.0))
                    phi = random.gamma(p_tot*b+0.5, 1.0/(delta.sum()+w))

            elif cross_trait == 'kron':
                # ---- separable Kronecker prior R = R_trait (x) R_anc ----
                s = {(pp, tt): np.sqrt(sigma[(pp, tt)]/get_n(pp, tt))
                     for pp in range(n_pop) for tt in range(n_trait)}
                Rt_inv = _safe_inv(R_trait)                                    # T x T
                Ra_sub_inv = {P: _safe_inv(R_anc[np.ix_(P, P)]) for P in patterns}

                # refresh global standardized-effect buffer from current beta
                alpha_glob[:] = np.nan
                for pp in range(n_pop):
                    for tt in range(n_trait):
                        alpha_glob[idx_dict[pp], pp, tt] = (beta[(pp, tt)]/s[(pp, tt)]).ravel()

                # (b) condition-conditional Gibbs for beta over (pp, tt)
                for pp in range(n_pop):
                    for tt in range(n_trait):
                        n_kt = get_n(pp, tt); p_kt = get_p(pp, tt); sigma_kt = sigma[(pp, tt)]
                        s_t = s[(pp, tt)]
                        psi_pp = psi[idx_dict[pp]]
                        diag_add = np.zeros((p_kt, 1))
                        mean_lin = np.zeros((p_kt, 1))                          # signed conditional mean
                        for P in patterns:
                            if pp not in P:
                                continue
                            lidx = pat_lidx[(P, pp)]
                            if lidx.size == 0:
                                continue
                            gidx = pat_gidx[P]
                            Pl = list(P)
                            kl = Pl.index(pp)
                            rai = Ra_sub_inv[P]                                 # |P| x |P|
                            psi_g = psi[gidx, 0]                                # (m,)
                            diag_add[lidx, 0] = Rt_inv[tt, tt]*rai[kl, kl]/psi_g
                            Asub = alpha_glob[np.ix_(gidx, Pl, list(range(n_trait)))]   # (m,|P|,T)
                            inner = np.einsum('mkt,t->mk', Asub, Rt_inv[tt])     # (m,|P|)
                            full = inner @ rai[kl, :]                           # (m,)
                            self_term = rai[kl, kl]*Rt_inv[tt, tt]*alpha_glob[gidx, pp, tt]
                            cross = full - self_term
                            mean_lin[lidx, 0] = -(s_t/psi_g)*cross
                        beta_mrg_adj = get_beta_mrg(pp, tt).copy() + mean_lin
                        sigma_eff = sigma_kt
                        if rho_e is not None and tt > 0:
                            for tt_prev in range(tt):
                                rho_et = rho_e[pp][tt, tt_prev]
                                if rho_et != 0.0:
                                    beta_mrg_adj -= rho_et*beta[(pp, tt_prev)]
                            rho_sq_sum = sum(rho_e[pp][tt, tp]**2 for tp in range(tt))
                            sigma_eff = sigma_kt*max(1.0 - rho_sq_sum, 0.01)
                        mm = 0; quad = 0.0
                        for kk in range(n_blk[pp]):
                            if blk_size[pp][kk] == 0:
                                continue
                            idx_blk = range(mm, mm+blk_size[pp][kk])
                            didx = blk_diag_idx[pp][kk]
                            dinvt = ld_blk[pp][kk].copy()
                            dinvt[didx, didx] += diag_add[idx_blk].ravel()
                            dinvt_chol = linalg.cholesky(dinvt, overwrite_a=True, check_finite=False)
                            beta_tmp = linalg.solve_triangular(dinvt_chol, beta_mrg_adj[idx_blk], trans='T', check_finite=False) \
                                       + np.sqrt(sigma_eff/n_kt)*random.randn(blk_size[pp][kk], 1)
                            beta[(pp, tt)][idx_blk] = linalg.solve_triangular(dinvt_chol, beta_tmp, trans='N', check_finite=False)
                            Cbeta = dinvt_chol @ beta[(pp, tt)][idx_blk]
                            quad += np.dot(Cbeta.ravel(), Cbeta.ravel())
                            mm += blk_size[pp][kk]
                        err = max(n_kt/2.0*(1.0-2.0*sum(beta[(pp, tt)]*get_beta_mrg(pp, tt))+quad),
                                  n_kt/2.0*sum(beta[(pp, tt)]**2/psi_pp))
                        sigma[(pp, tt)] = 1.0/random.gamma((n_kt+p_kt)/2.0, 1.0/err)
                        # refresh buffer for this (pp,tt) with updated beta & sigma
                        s[(pp, tt)] = np.sqrt(sigma[(pp, tt)]/n_kt)
                        alpha_glob[idx_dict[pp], pp, tt] = (beta[(pp, tt)]/s[(pp, tt)]).ravel()

                # (c) delta, shared psi (GIG with present-submatrix Kron quadratic), phi
                delta = random.gamma(a+b, 1.0/(psi+phi))
                xx = np.zeros((p_tot, 1))
                for P in patterns:
                    gidx = pat_gidx[P]
                    if gidx.size == 0:
                        continue
                    Pl = list(P)
                    rai = Ra_sub_inv[P]
                    Asub = alpha_glob[np.ix_(gidx, Pl, list(range(n_trait)))]
                    q = np.einsum('mkt,tu,kc,mcu->m', Asub, Rt_inv, rai, Asub)
                    xx[gidx, 0] += q
                for jj in range(p_tot):
                    while True:
                        try:
                            psi[jj] = gigrnd.gigrnd(a-0.5*n_grp[jj]*n_trait, 2.0*delta[jj,0], xx[jj,0])
                        except:
                            continue
                        else:
                            break
                psi[psi>1] = 1.0
                if phi_updt == True:
                    w = random.gamma(1.0, 1.0/(phi+1.0))
                    phi = random.gamma(p_tot*b+0.5, 1.0/(delta.sum()+w))

                # (d) update Kronecker factors via PX inverse-Wishart, with data
                #     augmentation for SNPs absent in some ancestries
                Afull = np.where(np.isnan(alpha_glob), 0.0, alpha_glob)
                for P in patterns:
                    Pc = [pp for pp in range(n_pop) if pp not in P]
                    if len(Pc) == 0:
                        continue
                    gidx = pat_gidx[P]
                    Pl = list(P)
                    rai = Ra_sub_inv[P]
                    Apres = alpha_glob[np.ix_(gidx, Pl, list(range(n_trait)))]  # (m,|P|,T)
                    Bmat = R_anc[np.ix_(Pc, Pl)] @ rai                          # (|Pc|,|P|)
                    mean_rows = np.einsum('ck,mkt->mct', Bmat, Apres)           # (m,|Pc|,T)
                    schur = R_anc[np.ix_(Pc, Pc)] - R_anc[np.ix_(Pc, Pl)] @ rai @ R_anc[np.ix_(Pl, Pc)]
                    schur = 0.5*(schur + schur.T)
                    Lrow = linalg.cholesky(schur + 1e-10*np.eye(len(Pc)), lower=True, check_finite=False)
                    Lcol = linalg.cholesky(R_trait + 1e-10*np.eye(n_trait), lower=True, check_finite=False)
                    psi_g = psi[gidx, 0]
                    Z = random.randn(gidx.size, len(Pc), n_trait)
                    draw = np.einsum('cd,mde,fe->mcf', Lrow, Z, Lcol)           # MN(0, schur, R_trait)
                    draw = mean_rows + np.sqrt(psi_g)[:, None, None]*draw
                    Afull[np.ix_(gidx, Pc, list(range(n_trait)))] = draw
                Afull_w = Afull/psi.reshape(-1, 1, 1)
                S_anc = np.einsum('gkt,tu,gmu->km', Afull, Rt_inv, Afull_w)
                R_anc = _sample_corr(S_anc, dof=p_tot*n_trait, nu0=n_pop+1.0)
                Ra_inv_full = _safe_inv(R_anc)
                S_tr = np.einsum('gkt,km,gmu->tu', Afull, Ra_inv_full, Afull_w)
                R_trait = _sample_corr(S_tr, dof=p_tot*n_pop, nu0=n_trait+1.0)

            # Posterior accumulation (shared across modes)
            if (itr > n_burnin) and (itr % thin == 0):
                for pp in range(n_pop):
                    for tt in range(n_trait):
                        beta_est[(pp, tt)] = beta_est[(pp, tt)] + beta[(pp, tt)]/n_pst
                        beta_sq_est[(pp, tt)] = beta_sq_est[(pp, tt)] + beta[(pp, tt)]**2/n_pst
                        sigma_est[(pp, tt)] = sigma_est[(pp, tt)] + sigma[(pp, tt)]/n_pst

                psi_est = psi_est + psi/n_pst
                phi_est = phi_est + phi/n_pst
                if cross_trait == 'mult':
                    psi_trait_est = psi_trait_est + psi_trait/n_pst
                    lam_est = lam_est + lam/n_pst
                elif cross_trait == 'mvcs':
                    for pp in range(n_pop):
                        R_cross_est[pp] = R_cross_est[pp] + R_cross[pp]/n_pst
                elif cross_trait == 'kron':
                    R_trait_est = R_trait_est + R_trait/n_pst
                    R_anc_est = R_anc_est + R_anc/n_pst

                if (write_pst == 'TRUE') and (meta == 'TRUE'):
                    for pp in range(n_pop):
                        for tt in range(n_trait):
                            beta_pst[(pp, tt)][:,[qq]] = beta[(pp, tt)]
                    qq += 1

    # convert standardized beta to per-allele beta
    if n_trait == 1:
        for pp in range(n_pop):
            beta_est[pp] /= het[pp]
            beta_sq_est[pp] /= het[pp]**2

        if (write_pst == 'TRUE') and (meta == 'TRUE'):
            for pp in range(n_pop):
                beta_pst[pp] /= het[pp]
    else:
        for pp in range(n_pop):
            for tt in range(n_trait):
                beta_est[(pp, tt)] /= het[(pp, tt)]
                beta_sq_est[(pp, tt)] /= het[(pp, tt)]**2

        if (write_pst == 'TRUE') and (meta == 'TRUE'):
            for pp in range(n_pop):
                for tt in range(n_trait):
                    beta_pst[(pp, tt)] /= het[(pp, tt)]

    # meta-analysis
    if meta == 'TRUE':
        if n_trait == 1:
            vv = np.zeros((p_tot, 1))
            zz = np.zeros((p_tot, 1))
            for pp in range(n_pop):
                vv[idx_dict[pp]] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)
                zz[idx_dict[pp]] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)*beta_est[pp]
            mu = zz/vv

            if write_pst == 'TRUE':
                vv = np.zeros((p_tot, 1))
                zz = np.zeros((p_tot, n_pst))
                for pp in range(n_pop):
                    vv[idx_dict[pp]] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)
                    zz[idx_dict[pp],:] += 1.0/(beta_sq_est[pp]-beta_est[pp]**2)*beta_pst[pp]
                mu_pst = zz/vv
        else:
            mu = {}
            mu_pst = {}
            for tt in range(n_trait):
                vv = np.zeros((p_tot, 1))
                zz = np.zeros((p_tot, 1))
                for pp in range(n_pop):
                    vv[idx_dict[pp]] += 1.0/(beta_sq_est[(pp, tt)]-beta_est[(pp, tt)]**2)
                    zz[idx_dict[pp]] += 1.0/(beta_sq_est[(pp, tt)]-beta_est[(pp, tt)]**2)*beta_est[(pp, tt)]
                mu[tt] = zz/vv

                if write_pst == 'TRUE':
                    vv = np.zeros((p_tot, 1))
                    zz = np.zeros((p_tot, n_pst))
                    for pp in range(n_pop):
                        vv[idx_dict[pp]] += 1.0/(beta_sq_est[(pp, tt)]-beta_est[(pp, tt)]**2)
                        zz[idx_dict[pp],:] += 1.0/(beta_sq_est[(pp, tt)]-beta_est[(pp, tt)]**2)*beta_pst[(pp, tt)]
                    mu_pst[tt] = zz/vv

    # write posterior effect sizes
    if n_trait == 1:
        for pp in range(n_pop):
            if phi_updt == True:
                eff_file = out_dir + '/' + '%s_%s_pst_eff_a%d_b%.1f_phiauto_chr%d.txt' % (out_name, pop[pp], a, b, chrom)
            else:
                eff_file = out_dir + '/' + '%s_%s_pst_eff_a%d_b%.1f_phi%1.0e_chr%d.txt' % (out_name, pop[pp], a, b, phi, chrom)

            snp_pp = [snp_dict['SNP'][ii] for ii in idx_dict[pp]]
            bp_pp = [snp_dict['BP'][ii] for ii in idx_dict[pp]]
            a1_pp = [snp_dict['A1'][ii] for ii in idx_dict[pp]]
            a2_pp = [snp_dict['A2'][ii] for ii in idx_dict[pp]]

            with open(eff_file, 'w') as ff:
                for snp, bp, a1, a2, beta_val in zip(snp_pp, bp_pp, a1_pp, a2_pp, beta_est[pp]):
                    ff.write('%d\t%s\t%d\t%s\t%s\t%.6e\n' % (chrom, snp, bp, a1, a2, beta_val.item()))
    else:
        for pp in range(n_pop):
            for tt in range(n_trait):
                if phi_updt == True:
                    eff_file = out_dir + '/' + '%s_%s_trait%d_pst_eff_a%d_b%.1f_phiauto_chr%d.txt' % (out_name, pop[pp], tt, a, b, chrom)
                else:
                    eff_file = out_dir + '/' + '%s_%s_trait%d_pst_eff_a%d_b%.1f_phi%1.0e_chr%d.txt' % (out_name, pop[pp], tt, a, b, phi, chrom)

                snp_pp = [snp_dict['SNP'][ii] for ii in idx_dict[pp]]
                bp_pp = [snp_dict['BP'][ii] for ii in idx_dict[pp]]
                a1_pp = [snp_dict['A1'][ii] for ii in idx_dict[pp]]
                a2_pp = [snp_dict['A2'][ii] for ii in idx_dict[pp]]

                with open(eff_file, 'w') as ff:
                    for snp, bp, a1, a2, beta_val in zip(snp_pp, bp_pp, a1_pp, a2_pp, beta_est[(pp, tt)]):
                        ff.write('%d\t%s\t%d\t%s\t%s\t%.6e\n' % (chrom, snp, bp, a1, a2, beta_val.item()))

    if meta == 'TRUE':
        if n_trait == 1:
            if phi_updt == True:
                eff_file = out_dir + '/' + '%s_META_pst_eff_a%d_b%.1f_phiauto_chr%d.txt' % (out_name, a, b, chrom)
            else:
                eff_file = out_dir + '/' + '%s_META_pst_eff_a%d_b%.1f_phi%1.0e_chr%d.txt' % (out_name, a, b, phi, chrom)

            with open(eff_file, 'w') as ff:
                if write_pst == 'TRUE':
                    for snp, bp, a1, a2, beta_val in zip(snp_dict['SNP'], snp_dict['BP'], snp_dict['A1'], snp_dict['A2'], mu_pst):
                        ff.write(('%d\t%s\t%d\t%s\t%s' + '\t%.6e'*n_pst + '\n') % (chrom, snp, bp, a1, a2, *beta_val))
                else:
                    for snp, bp, a1, a2, beta_val in zip(snp_dict['SNP'], snp_dict['BP'], snp_dict['A1'], snp_dict['A2'], mu):
                        ff.write('%d\t%s\t%d\t%s\t%s\t%.6e\n' % (chrom, snp, bp, a1, a2, beta_val.item()))
        else:
            for tt in range(n_trait):
                if phi_updt == True:
                    eff_file = out_dir + '/' + '%s_META_trait%d_pst_eff_a%d_b%.1f_phiauto_chr%d.txt' % (out_name, tt, a, b, chrom)
                else:
                    eff_file = out_dir + '/' + '%s_META_trait%d_pst_eff_a%d_b%.1f_phi%1.0e_chr%d.txt' % (out_name, tt, a, b, phi, chrom)

                with open(eff_file, 'w') as ff:
                    if write_pst == 'TRUE':
                        for snp, bp, a1, a2, beta_val in zip(snp_dict['SNP'], snp_dict['BP'], snp_dict['A1'], snp_dict['A2'], mu_pst[tt]):
                            ff.write(('%d\t%s\t%d\t%s\t%s' + '\t%.6e'*n_pst + '\n') % (chrom, snp, bp, a1, a2, *beta_val))
                    else:
                        for snp, bp, a1, a2, beta_val in zip(snp_dict['SNP'], snp_dict['BP'], snp_dict['A1'], snp_dict['A2'], mu[tt]):
                            ff.write('%d\t%s\t%d\t%s\t%s\t%.6e\n' % (chrom, snp, bp, a1, a2, beta_val.item()))

    # print estimated phi
    if phi_updt == True:
        print('... Estimated global shrinkage parameter: %1.2e ...' % np.float64(phi_est).item())

    # print learned psi_trait prior rates
    if n_trait > 1 and cross_trait == 'mult' and lambda_updt:
        print('... Estimated psi_trait prior rates lambda_t: %s ...'
              % ', '.join('%1.2e' % v for v in lam_est))

    # write learned cross-condition correlation matrices
    if n_trait > 1 and cross_trait == 'mvcs':
        corr_file = out_dir + '/' + '%s_corr_mvcs_chr%d.txt' % (out_name, chrom)
        with open(corr_file, 'w') as ff:
            for pp in range(n_pop):
                ff.write('# posterior-mean cross-trait correlation, population %s\n' % pop[pp])
                for row in R_cross_est[pp]:
                    ff.write('\t'.join('%.4f' % v for v in row) + '\n')
        print('... Posterior-mean cross-trait correlation (pop %s):\n%s' % (pop[0], np.array2string(R_cross_est[0], precision=3)))
    if n_trait > 1 and cross_trait == 'kron':
        corr_file = out_dir + '/' + '%s_corr_kron_chr%d.txt' % (out_name, chrom)
        with open(corr_file, 'w') as ff:
            ff.write('# posterior-mean cross-trait correlation R_trait\n')
            for row in R_trait_est:
                ff.write('\t'.join('%.4f' % v for v in row) + '\n')
            ff.write('# posterior-mean cross-ancestry correlation R_anc (pop order: %s)\n' % ','.join(pop))
            for row in R_anc_est:
                ff.write('\t'.join('%.4f' % v for v in row) + '\n')
        print('... Posterior-mean R_trait:\n%s' % np.array2string(R_trait_est, precision=3))
        print('... Posterior-mean R_anc:\n%s' % np.array2string(R_anc_est, precision=3))

    print('... Done ...')
