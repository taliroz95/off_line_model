"""tjm.py  -  Transfer Joint Matching (Long, Wang, Ding, Sun & Yu, CVPR 2014).

Unsupervised domain adaptation = MMD feature matching in a shared subspace PLUS L2,1-norm
SOURCE-INSTANCE re-weighting (structured row-sparsity that down-weights source instances that do not
transfer). Kernelized so the L2,1 acts on source-instance rows of A. Given labeled source Xs and
UNLABELED target Xt it returns embeddings (Zs, Zt) and the (possibly sub-sampled) source index; a
classifier is trained on Zs and predicts Zt. RBF kernel with a median-heuristic bandwidth keeps the
kernel full rank even when n_instances > n_features (the trial level). No external DA library.

Objective (kernel form):  min_A tr(A' K M K A) + lambda * ||A_source||_{2,1}
                           s.t.  A' K H K A = I
solved by an iterated generalized eigen-decomposition with a re-weighted diagonal G on source rows.
"""
import numpy as np
from scipy.linalg import eigh


def _median_gamma(X, rng, cap=500):
    if len(X) > cap:
        X = X[rng.choice(len(X), cap, replace=False)]
    XX = (X * X).sum(1)
    D = XX[:, None] + XX[None, :] - 2 * X @ X.T
    d = D[np.triu_indices(len(X), 1)]
    d = d[d > 0]
    med = np.median(d) if len(d) else 1.0
    return 1.0 / (med + 1e-12)


def _rbf(X, Y, gamma):
    XX = (X * X).sum(1)[:, None]
    YY = (Y * Y).sum(1)[None, :]
    D = np.clip(XX + YY - 2 * X @ Y.T, 0, None)
    return np.exp(-gamma * D)


def tjm_embed(Xs, Xt, dim=10, lmbda=1.0, T=4, max_src=600, rs=0):
    """Return (Zs, Zt, src_idx). src_idx indexes the (sub-sampled) source rows so labels line up."""
    rng = np.random.default_rng(rs)
    if len(Xs) > max_src:
        src_idx = rng.choice(len(Xs), max_src, replace=False)
        Xs = Xs[src_idx]
    else:
        src_idx = np.arange(len(Xs))
    ns, nt = len(Xs), len(Xt)
    n = ns + nt
    X = np.vstack([Xs, Xt])
    gamma = _median_gamma(X, rng)
    K = _rbf(X, X, gamma)
    e = np.vstack([np.ones((ns, 1)) / ns, -np.ones((nt, 1)) / nt])
    M = e @ e.T
    M = M / (np.linalg.norm(M) + 1e-12)
    H = np.eye(n) - np.ones((n, n)) / n
    KHK = K @ H @ K
    KHK = (KHK + KHK.T) / 2 + 1e-3 * np.eye(n)
    KMK = K @ M @ K
    dim = int(max(2, min(dim, n - 2)))
    G = np.zeros(n)
    G[:ns] = 1.0
    A = np.zeros((n, dim))
    for _ in range(T):
        left = KMK + lmbda * np.diag(G)
        left = (left + left.T) / 2
        try:
            _, V = eigh(left, KHK)
        except np.linalg.LinAlgError:
            _, V = eigh(left, KHK + 1e-2 * np.eye(n))
        A = V[:, :dim]
        rn = np.sqrt((A[:ns] ** 2).sum(1)) + 1e-8
        G = np.zeros(n)
        G[:ns] = 1.0 / (2 * rn)
    Z = K @ A
    return Z[:ns], Z[ns:], src_idx
