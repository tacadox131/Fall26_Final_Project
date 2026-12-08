"""PA09: implement these three functions. See problem.md for the exact contract."""
import numpy as np
from support import (strong_wolfe, steepest_descent, quadratic, quadratic_gradient,
                     rosenbrock, rosenbrock_gradient)


def _inf_norm(v):
    return float(np.linalg.norm(v, np.inf))


def _curvature_ok(s, y, curvature_tol):
    """Relative curvature test from problem.md: accept iff scale > 0 and ys > tol*scale."""
    ys = float(y @ s)
    scale = float(np.linalg.norm(y, 2) * np.linalg.norm(s, 2))
    return scale != 0.0 and ys > curvature_tol * scale


def inverse_update(H, s, y, curvature_tol=1e-12):
    """Return inverse BFGS, or a copy of H if the relative curvature test fails.

    Do not mutate inputs. Use the formula and skip criterion in problem.md.
    """
    H = np.asarray(H, dtype=float)
    s = np.asarray(s, dtype=float)
    y = np.asarray(y, dtype=float)
    if not _curvature_ok(s, y, curvature_tol):
        return H.copy()
    ys = float(y @ s)
    rho = 1.0 / ys
    V = np.eye(H.shape[0]) - rho * np.outer(s, y)
    return V @ H @ V.T + rho * np.outer(s, s)


def solve(f, g, x0, H0=None, tol=1e-8, max_iter=200,
          line_search=strong_wolfe, curvature_tol=1e-12):
    """Integrate inverse BFGS with the supplied line search.

    Return x, objective, gradient, status, converged, iterations, nfev, ngev,
    and history. Count all f/g calls, including those inside line_search.
    H0 defaults to I. Check convergence initially and after accepted steps.
    Use the callable passed in line_search; tests also supply a failure stub.
    """
    x = np.array(x0, dtype=float, copy=True)
    n = x.size
    H = np.eye(n) if H0 is None else np.array(H0, dtype=float, copy=True)

    counts = {'nfev': 0, 'ngev': 0}

    def f_counted(z):
        counts['nfev'] += 1
        return float(f(z))

    def g_counted(z):
        counts['ngev'] += 1
        return np.asarray(g(z), dtype=float)

    fx = f_counted(x)
    gx = g_counted(x)
    history = [{'iteration': 0, 'objective': fx, 'gradient_norm': _inf_norm(gx),
                'step': 0.0, 'curvature': None, 'skipped': False}]
    iterations = 0

    if not (np.isfinite(fx) and np.all(np.isfinite(gx))):
        status = 'nonfinite'
    elif _inf_norm(gx) <= tol:
        status = 'converged'
    else:
        status = None

    while status is None:
        if iterations >= max_iter:
            status = 'max_iter'
            break

        p = -H @ gx
        if not np.all(np.isfinite(p)):
            status = 'nonfinite'
            break
        if float(gx @ p) >= 0.0:
            status = 'not_descent'
            break

        alpha = line_search(f_counted, g_counted, x.copy(), p.copy(), fx, gx.copy())
        if alpha is None:
            status = 'line_search_failed'
            break

        x_new = x + alpha * p
        f_new = f_counted(x_new)
        g_new = g_counted(x_new)
        if not (np.isfinite(f_new) and np.all(np.isfinite(g_new))
                and np.all(np.isfinite(x_new))):
            status = 'nonfinite'
            break

        s = x_new - x
        y = g_new - gx
        skipped = not _curvature_ok(s, y, curvature_tol)
        H = inverse_update(H, s, y, curvature_tol)

        x, fx, gx = x_new, f_new, g_new
        iterations += 1
        history.append({'iteration': iterations, 'objective': fx,
                        'gradient_norm': _inf_norm(gx), 'step': _inf_norm(s),
                        'curvature': float(s @ y), 'skipped': bool(skipped)})

        if _inf_norm(gx) <= tol:
            status = 'converged'

    return (x, fx, gx, status, status == 'converged', iterations,
            counts['nfev'], counts['ngev'], history)


_FIELDS = ('x', 'objective', 'gradient', 'status', 'converged', 'iterations',
           'nfev', 'ngev', 'history')


def _as_record(result):
    """Normalise a solver result to a dict keyed by the contract field names."""
    if isinstance(result, dict):
        return dict(result)
    return dict(zip(_FIELDS, result))


def experiment():
    """Return quadratic and rosenbrock dictionaries, each with bfgs and steepest.

    Starts: (2,-1) for quadratic, (-1.2,1) for Rosenbrock.
    Use tol=1e-8 and max_iter=200 for both methods. Steepest descent is supplied.
    Keep failure results: exhausting 200 steps is valid evidence, not a zero.
    """
    problems = {
        'quadratic': (quadratic, quadratic_gradient, np.array([2.0, -1.0])),
        'rosenbrock': (rosenbrock, rosenbrock_gradient, np.array([-1.2, 1.0])),
    }
    out = {}
    for name, (f, g, x0) in problems.items():
        bfgs_result = solve(f, g, x0, tol=1e-8, max_iter=200)
        steep_result = steepest_descent(f, g, x0, tol=1e-8, max_iter=200)
        out[name] = {'bfgs': _as_record(bfgs_result),
                     'steepest': _as_record(steep_result)}
    return out