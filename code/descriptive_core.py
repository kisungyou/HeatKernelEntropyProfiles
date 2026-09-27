"""Shared descriptive examples for Statistical Resolution of Heat-Kernel Diversity Profiles.

These routines describe fixed weighted point sets. They neither delete self-pairs
nor provide population confidence intervals. The separate heat_profile module
implements the paper's independent-sample estimators and numerical certificates.
Legacy finite-series clipping is an explicit approximation option, not a claim
of certified numerical error. Valid published examples retain their displayed
values; estimators reject invalid geometry or weights instead of repairing them.
"""
import numpy as np

BASE_SEED = 7
CONFIGURATIONS = ("Unimodal vMF", "Antipodal", "Girdle", "Four modes", "Duplicates")


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _positive_scale(value):
    value = np.asarray(value, dtype=float)
    if value.ndim != 0 or not np.isfinite(value) or value <= 0:
        raise ValueError("angular scale must be finite and strictly positive")
    return float(value)


def validate_measure(X, w):
    """Validate a spherical probability measure without changing coordinates/weights."""
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    if X.ndim != 2 or X.shape[1] != 3 or not len(X) or np.any(~np.isfinite(X)):
        raise ValueError("finite nonempty n-by-3 coordinates required")
    if np.any(np.abs(np.linalg.norm(X, axis=1) - 1) > 1e-10):
        raise ValueError("coordinates must have unit norm; normalize explicitly during construction")
    if w.shape != (len(X),) or np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError("one finite nonnegative weight per observation required")
    if not np.isclose(w.sum(), 1.0, rtol=0, atol=1e-12):
        raise ValueError("weights must sum to one; normalize explicitly during construction")
    return X, w


def display_name(name):
    return {
        "Unimodal vMF": "Unimodal",
        "Antipodal": "Antipodal",
        "Girdle": "Girdle",
        "Four modes": "Four Modes",
        "Duplicates": "Duplicates",
    }.get(name, name)


def normalize(x):
    """Explicitly normalize finite, nonzero vectors; never repair zero vectors."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 1 or x.shape[-1] != 3 or not np.all(np.isfinite(x)):
        raise ValueError("finite three-dimensional vectors required")
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norms == 0) or np.any(~np.isfinite(norms)):
        raise ValueError("nonzero finite vector norms required")
    return x / norms


def sample_uniform_s2(n, rng):
    _positive_integer(n, "n")
    z = 2 * rng.random(n) - 1
    phi = 2 * np.pi * rng.random(n)
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def sample_vmf_s2(mu, kappa, n, rng):
    _positive_integer(n, "n")
    if not np.isfinite(kappa) or not 0 <= kappa <= 350:
        raise ValueError("this sampler requires concentration in [0, 350]")
    mu = normalize(np.asarray(mu, dtype=float)[None, :])[0]
    u = rng.random(n)
    if kappa < 1e-10:
        z = 2 * u - 1
    else:
        z = -1 + np.log1p(u * np.expm1(2 * kappa)) / kappa
    phi = 2 * np.pi * rng.random(n)
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    pts = np.column_stack([r * np.cos(phi), r * np.sin(phi), z])
    north = np.array([0.0, 0.0, 1.0])
    if np.allclose(mu, north):
        return pts
    if np.allclose(mu, -north):
        pts[:, 2] *= -1
        return pts
    v = np.cross(north, mu)
    s = np.linalg.norm(v)
    c = float(np.dot(north, mu))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))
    return pts @ R.T


def fibonacci_sphere(n):
    _positive_integer(n, "n")
    i = np.arange(n)
    phi = np.pi * (3 - np.sqrt(5))
    z = 1 - 2 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1 - z * z))
    theta = phi * i
    return np.column_stack([r * np.cos(theta), r * np.sin(theta), z])


def make_synthetic(n=300, seed=BASE_SEED, kappa=140):
    """Fixed-count descriptive gallery, not an iid mixture experiment."""
    _positive_integer(n, "n")
    if n % 60:
        raise ValueError("gallery size must be divisible by 60")
    rng = np.random.default_rng(seed)
    w = np.ones(n) / n
    rows = []
    rows.append(("Unimodal vMF", sample_vmf_s2([0, 0, 1], kappa, n, rng), w))
    rows.append(("Antipodal", np.vstack([
        sample_vmf_s2([0, 0, 1], kappa, n // 2, rng),
        sample_vmf_s2([0, 0, -1], kappa, n // 2, rng)]), w))
    phi = 2 * np.pi * rng.random(n)
    z = np.clip(rng.normal(0, 0.035, n), -0.12, 0.12)
    r = np.sqrt(np.maximum(0, 1 - z * z))
    rows.append(("Girdle", np.column_stack([r * np.cos(phi), r * np.sin(phi), z]), w))
    centers = normalize(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float))
    rows.append(("Four modes", np.vstack([sample_vmf_s2(c, kappa, n // 4, rng) for c in centers]), w))
    rows.append(("Duplicates", np.repeat(fibonacci_sphere(30), n // 30, axis=0), w))
    return rows


def make_synthetic_one(kind, n=180, seed=0, kappa=100):
    """One fixed-count construction for the descriptive replication study."""
    _positive_integer(n, "n")
    if n % 20:
        raise ValueError("replication size must be divisible by 20")
    rng = np.random.default_rng(seed)
    w = np.ones(n) / n
    if kind == "Unimodal vMF":
        return sample_vmf_s2([0, 0, 1], kappa, n, rng), w
    if kind == "Antipodal":
        return np.vstack([sample_vmf_s2([0, 0, 1], kappa, n // 2, rng),
                          sample_vmf_s2([0, 0, -1], kappa, n // 2, rng)]), w
    if kind == "Girdle":
        phi = 2 * np.pi * rng.random(n)
        z = np.clip(rng.normal(0, 0.045, n), -0.15, 0.15)
        r = np.sqrt(np.maximum(0, 1 - z * z))
        return np.column_stack([r * np.cos(phi), r * np.sin(phi), z]), w
    if kind == "Four modes":
        centers = normalize(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float))
        return np.vstack([sample_vmf_s2(c, kappa, n // 4, rng) for c in centers]), w
    if kind == "Duplicates":
        r = 20
        return np.repeat(fibonacci_sphere(r), n // r, axis=0), w
    raise ValueError(kind)


def make_digits():
    """Descriptive full-data PCA; coordinate weights are observation-dependent.

    Data: UCI Optical Recognition of Handwritten Digits, Alpaydin and Kaynak,
    https://doi.org/10.24432/C50P49 (CC BY 4.0), distributed with scikit-learn.
    """
    from sklearn.datasets import load_digits
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    data = load_digits()
    y = data.target
    Xs = StandardScaler().fit_transform(data.data)
    X = normalize(PCA(n_components=3, random_state=0).fit_transform(Xs))
    keep = []
    for c in np.unique(y):
        keep.extend(np.where(y == c)[0][:30])
    keep = np.array(keep)
    X = X[keep]
    y = y[keep]
    rows = []
    rows.append(("Digits all", X, np.ones(len(X)) / len(X)))
    score = X[:, 0]
    w = np.exp(2.5 * score)
    w = w / w.sum()
    rows.append(("Digits weighted", X, w))
    idx = np.where((y == 0) | (y == 1))[0]
    rows.append(("Digits 0/1", X[idx], np.ones(len(idx)) / len(idx)))
    return rows


def spectral_energies_s2(X, w, Lmax=180, *, legacy_clip=1e-13):
    """Descriptive finite-series energy, without a numerical certificate.

    The explicit legacy_clip option reproduces the original examples by setting
    energies of magnitude below 1e-13 to zero. Set legacy_clip=0 to inspect that
    sensitivity. This is not the certified evaluator in heat_profile.py.
    Inputs must already have unit norms and normalized nonnegative weights.
    Dot products alone are rounded back into [-1, 1] for floating arithmetic.
    """
    if not isinstance(Lmax, (int, np.integer)) or Lmax < 0:
        raise ValueError("Lmax must be a nonnegative integer")
    if not np.isfinite(legacy_clip) or legacy_clip < 0:
        raise ValueError("legacy_clip must be finite and nonnegative")
    X, w = validate_measure(X, w)
    C = np.clip(X @ X.T, -1.0, 1.0)
    W = np.outer(w, w)
    B = np.empty(Lmax + 1)
    P0 = np.ones_like(C)
    B[0] = np.sum(W * P0)
    if Lmax >= 1:
        P1 = C.copy()
        B[1] = 3 * np.sum(W * P1)
    Pm2 = P0
    Pm1 = P1 if Lmax >= 1 else P0
    for ell in range(2, Lmax + 1):
        P = ((2 * ell - 1) * C * Pm1 - (ell - 1) * Pm2) / ell
        B[ell] = (2 * ell + 1) * np.sum(W * P)
        Pm2, Pm1 = Pm1, P
    if legacy_clip:
        B[np.abs(B) < legacy_clip] = 0.0
    return B


def heat_from_B(B, alpha_deg):
    """Transform a finite descriptive series at a positive angular scale."""
    B = np.asarray(B, dtype=float)
    if B.ndim != 1 or B.size == 0 or np.any(~np.isfinite(B)):
        raise ValueError("finite nonempty energy vector required")
    alpha_deg = _positive_scale(alpha_deg)
    alpha = np.deg2rad(alpha_deg)
    with np.errstate(over="ignore", under="ignore"):
        t = alpha ** 2 / 8.0
    if not np.isfinite(t) or t <= 0:
        raise ValueError("angular scale has unrepresentable diffusion time")
    ell = np.arange(len(B))
    lam = ell * (ell + 1)  # S^2
    coeff = np.exp(-2 * t * lam)
    A = float(np.dot(coeff, B))
    kdiag = float(np.dot(coeff, 2 * ell + 1))
    if not np.isfinite(A) or A <= 0:
        raise ValueError("truncated heat power must be finite and positive")
    U = 1.0 / A
    G = kdiag / A
    return U, G, A, kdiag


def lc_diversity(X, w, alpha_deg):
    X, w = validate_measure(X, w)
    C = np.clip(X @ X.T, -1.0, 1.0)
    d = np.arccos(C)
    alpha = np.deg2rad(_positive_scale(alpha_deg))
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("angular scale is unrepresentable in radians")
    Z = np.exp(-(d / alpha) ** 2)
    return float(1.0 / (w @ Z @ w))


def metrics(X, w, B=None, degs=(5, 15, 45)):
    X, w = validate_measure(X, w)
    if B is None:
        B = spectral_energies_s2(X, w)
    R = float(np.linalg.norm(w @ X))
    Q = (X.T * w) @ X
    p = X.shape[1]
    B2 = float(p * (p + 2) / 2 * np.linalg.norm(Q - np.eye(p) / p, "fro") ** 2)
    out = {"n": len(w), "ESS": float(1 / np.sum(w * w)),
           "ESSH": float(np.exp(-np.sum(w * np.log(np.maximum(w, 1e-300))))),
           "R": R, "B2": B2}
    for deg in degs:
        U, G, A, kd = heat_from_B(B, deg)
        out[f"U{deg}"] = U
        out[f"g{deg}"] = G
        out[f"lc{deg}"] = lc_diversity(X, w, deg)
    return out


def profile_values(B, deg_grid):
    U, G, Avals = [], [], []
    for d in deg_grid:
        u, g, a, _ = heat_from_B(B, d)
        U.append(u)
        G.append(g)
        Avals.append(a)
    return np.array(U), np.array(G), np.array(Avals)

def descriptive_replications(reps=30):
    """Appendix D construction, retaining all profiles for descriptive IQRs."""
    _positive_integer(reps, "reps")
    angles = np.geomspace(5, 100, 55)
    profiles = {}
    for kind in CONFIGURATIONS:
        Gs, Us = [], []
        for r in range(reps):
            X, w = make_synthetic_one(kind, n=180, seed=1000 + 37*r + len(kind))
            B = spectral_energies_s2(X, w, Lmax=120)
            U, G, _ = profile_values(B, angles)
            Gs.append(G)
            Us.append(U)
        profiles[kind] = {"effective_number": np.asarray(Gs), "occupied_volume": np.asarray(Us)}
    return angles, profiles


def importance_replications(reps=40):
    """Appendix D descriptive self-normalized importance-sampling illustration.

    The weights depend on sampled coordinates. The q25/q75 range across these
    replications is descriptive variation, not a population confidence band.
    """
    _positive_integer(reps, "reps")
    rng = np.random.default_rng(3001)
    n, kappa = 400, 18.0
    angles = np.geomspace(5, 120, 60)
    mu1, mu2 = np.array([0., 0., 1.]), np.array([0., 0., -1.])
    c = kappa / np.sinh(kappa)
    Gs, Us, ESS = [], [], []
    for _ in range(reps):
        X = sample_uniform_s2(n, rng)
        rho = 0.5*c*np.exp(kappa*(X @ mu1)) + 0.5*c*np.exp(kappa*(X @ mu2))
        w = rho/rho.sum()
        ESS.append(1/np.sum(w*w))
        B = spectral_energies_s2(X, w, Lmax=140)
        U, G, _ = profile_values(B, angles)
        Gs.append(G)
        Us.append(U)
    return angles, np.asarray(Gs), np.asarray(Us), np.asarray(ESS)
