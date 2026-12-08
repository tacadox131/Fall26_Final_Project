"""Final Project Code. Reuse corrected PA08/PA09 kernels with attribution."""
import numpy as np
import broyden
import bfgs
from model import model,jacobian,objective,gradient,data,TRUTH,START,physical

def fit_exact(t, z, q0):
    """Solve the square noiseless residual system F(q) = z - model(q, t) = 0 with Broyden's method.

    H0 is the inverse of the residual Jacobian at q0, computed once (njev = 1).
    Returns the broyden.solve result dictionary.
    """
    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)
    q = np.asarray(q0, dtype=float).copy()
    n = q.size
    if t.size != n or z.size != n:
        raise ValueError("System must be square: len(t) == len(z) == len(q0)")

    def F(qv):
        return z - np.asarray(model(qv, t), dtype=float)

    # F = z - m, so dF/dq = -dm/dq
    DF = -np.asarray(jacobian(q, t), dtype=float)
    H = np.linalg.inv(DF)

    result = broyden.solve(F, q, H, tol=1e-10, max_iter=100)
    result["njev"] = 1
    return result


def fit_noisy(t, z, q0):
    """Minimize f(q) = 0.5 * r^T r with BFGS. tol=1e-8, max_iter=500.

    Returns the PA09 record from bfgs._as_record, with the solver status unchanged.
    """
    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)
    q0 = np.asarray(q0, dtype=float)

    def f_of_q(q):
        return objective(q, t, z)

    def g_of_q(q):
        return gradient(q, t, z)

    result = bfgs.solve(
        f_of_q,
        g_of_q,
        q0,
        H0=None,              # None means H_0 = I
        tol=1e-8,
        max_iter=500,
    )
    return bfgs._as_record(result)

def diagnostics(q, t, z, truth):
    """Compute residual/objective/gradient, Jacobian singular values/condition,
    relative physical-parameter error, and RMS noiseless prediction error.

    All quantities come from q itself, not from solver metadata.
    """
    q = np.asarray(q, dtype=float)
    truth = np.asarray(truth, dtype=float)
    t = np.asarray(t, dtype=float)
    z = np.asarray(z, dtype=float)

    # r = m(t; q) - z
    m_q = np.asarray(model(q, t), dtype=float)
    r = m_q - z
    residual_norm = float(np.linalg.norm(r))

    f = float(objective(q, t, z))
    grad = np.asarray(gradient(q, t, z), dtype=float)
    gradient_norm = float(np.max(np.abs(grad)))  # infinity norm of J^T r

    # relative error in physical coordinates (a, b, c)
    p_q = np.asarray(physical(q), dtype=float)
    p_truth = np.asarray(physical(truth), dtype=float)
    parameter_error = float(np.linalg.norm(p_q - p_truth) / np.linalg.norm(p_truth))

    # RMS noiseless prediction error: m(t; q) against m(t; truth)
    m_truth = np.asarray(model(truth, t), dtype=float)
    prediction_error = float(np.sqrt(np.mean((m_q - m_truth) ** 2)))

    # Jacobian of m at q only (40x3): singular values and condition number
    J = np.asarray(jacobian(q, t), dtype=float)
    singular_values = np.linalg.svd(J, compute_uv=False)
    smin = singular_values.min()
    condition_number = float(singular_values.max() / smin) if smin > 0 else float("inf")

    return {
        "objective": f,
        "gradient": grad,
        "gradient_norm": gradient_norm,
        "residual": r,
        "residual_norm": residual_norm,
        "parameter_error": parameter_error,
        "prediction_error": prediction_error,
        "singular_values": singular_values,
        "condition": condition_number,
    }

def gradient_check(q, t, z, direction, steps):
    """Normalize direction; return absolute centered-difference errors for steps."""
    q = np.asarray(q, dtype=float)
    d = np.asarray(direction, dtype=float)
    norm_d = np.linalg.norm(d)
    if norm_d == 0.0:
        raise ValueError("direction must be nonzero")
    d = d / norm_d

    # Analytic directional derivative: grad f(q) . d
    analytic = float(np.dot(np.asarray(gradient(q, t, z), dtype=float), d))

    steps = np.atleast_1d(np.asarray(steps, dtype=float))
    errors = np.empty(steps.size)
    for i, h in enumerate(steps):
        f_plus = float(objective(q + h * d, t, z))
        f_minus = float(objective(q - h * d, t, z))
        fd = (f_plus - f_minus) / (2.0 * h)   # centered difference
        errors[i] = abs(fd - analytic)

    return errors

def run_case(T, seed, sigma=0.001, q0=None):
    """Fit the supplied 40-point data, then return diagnostics and solver metadata.

    Default q0=START. Required additional keys: T,seed,sigma,status,converged,
    iterations,nfev,ngev,q. Preserve failures in the experimental record.
    """
    if q0 is None:
        q0 = START

    # 1. make the data
    t, z = data(T, seed, sigma)

    # 2. fit; a raised exception is kept as a failure record
    try:
        fit = fit_noisy(t, z, q0)
    except Exception as exc:
        return {
            "T": T,
            "seed": seed,
            "sigma": sigma,
            "status": "exception",
            "converged": False,
            "iterations": None,
            "nfev": None,
            "ngev": None,
            "q": None,
            "objective": None,
            "residual_norm": None,
            "gradient_norm": None,
            "condition": None,
            "parameter_error": None,
            "prediction_error": None,
            "error": repr(exc),
        }

    q_hat = fit["x"]

    # 3. measure the fit at q_hat
    d = diagnostics(q_hat, t, z, TRUTH)

    # 4. build one record
    return {
        "T": T,
        "seed": seed,
        "sigma": sigma,
        "status": fit["status"],
        "converged": fit["converged"],
        "iterations": fit["iterations"],
        "nfev": fit["nfev"],
        "ngev": fit["ngev"],
        "q": list(q_hat),
        "objective": d["objective"],
        "residual_norm": d["residual_norm"],
        "gradient_norm": d["gradient_norm"],
        "condition": d["condition"],
        "parameter_error": d["parameter_error"],
        "prediction_error": d["prediction_error"],
        "error": None,
    }
