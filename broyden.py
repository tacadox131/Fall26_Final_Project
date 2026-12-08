"""PA08: Broyden's good method."""
import numpy as np
from support import circle, circle_jacobian, newton


def _finite(v):
    return bool(np.all(np.isfinite(v)))


def good_update(H, s, y, breakdown_tol=1e-14):
    """Inverse of Broyden's good Jacobian update, or None on relative breakdown.

    Do not mutate H, s, or y. The denominator test is specified in problem.md.
    """
    H = np.asarray(H, dtype=float)
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=float)
    v = H @ y
    scale = np.linalg.norm(s, 2) * np.linalg.norm(v, 2)
    if scale == 0 or abs(s @ v) <= breakdown_tol * scale:
        return None
    return H + np.outer(s - v, s @ H) / (s @ v)


def solve(F, x0, H0, tol=1e-10, max_iter=60, breakdown_tol=1e-14):
    """Return x, residual, status, converged, iterations, nfev, and history.

    Evaluate the initial residual. Each accepted trial costs one additional F.
    Check residual convergence before attempting the next update. H0 is supplied.
    """
    x = np.array(x0, dtype=float, copy=True)
    H = np.array(H0, dtype=float, copy=True)
    Fx = np.array(F(x), dtype=float, copy=True)
    nfev = 1
    iterations = 0
    residual = float(np.linalg.norm(Fx, np.inf))
    history = [{'iteration': 0, 'residual': residual, 'step': 0.0}]

    status = None
    if not _finite(Fx):
        status = 'nonfinite'
    elif residual <= tol:
        status = 'converged'

    while status is None:
        if iterations >= max_iter:
            status = 'max_iter'
            break

        s = -H @ Fx
        F_old = Fx
        x = x + s
        Fx = np.array(F(x), dtype=float, copy=True)
        nfev += 1
        iterations += 1
        residual = float(np.linalg.norm(Fx, np.inf))
        step = float(np.linalg.norm(s, np.inf))
        history.append({'iteration': iterations, 'residual': residual, 'step': step})

        if not _finite(Fx):
            status = 'nonfinite'
        elif residual <= tol:
            status = 'converged'
        elif iterations >= max_iter:
            status = 'max_iter'
        else:
            H_next = good_update(H, s, Fx - F_old, breakdown_tol)
            if H_next is None:
                status = 'breakdown'
            else:
                H = H_next

    return {
        'x': x,
        'residual': Fx,
        'status': status,
        'converged': status == 'converged',
        'iterations': iterations,
        'nfev': nfev,
        'history': history,
    }


def experiment():
    """Return {'broyden': result, 'newton': result} on the circle example.

    Use x0=(.5,.5), H0=solve(J(x0),I), tol=1e-10, max_iter=60.
    Add njev=1 to the Broyden result for its initialization. Newton is supplied.
    """
    x0 = np.array([0.5, 0.5])
    H0 = np.linalg.solve(circle_jacobian(x0), np.eye(2))
    broyden = solve(circle, x0, H0, tol=1e-10, max_iter=60)
    broyden['njev'] = 1
    newton_result = newton(circle, circle_jacobian, x0, tol=1e-10, max_iter=60)
    return {'broyden': broyden, 'newton': newton_result}