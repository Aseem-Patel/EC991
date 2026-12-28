import numpy as np
from numba import njit


# >>> golden_section
@njit
def golden_section(f, lo, hi, args=(), tol=1e-8):
    """
    Maximise f(x, *args) over x in [lo, hi] by golden-section search. Keep two interior
    points at the golden ratios of the bracket, drop the end beyond the worse one, and
    reuse the better one, so each step costs one evaluation and shrinks the
    bracket by 0.618. Assumes f has one peak on [lo, hi]. Returns the maximiser,
    the maximum and the number of evaluations. f is compiled with @njit; for an
    ordinary Python function call `golden_section.py_func`.
    """
    g = (np.sqrt(5) - 1) / 2
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = f(x1, *args), f(x2, *args)
    evals = 2
    while hi - lo > tol:
        if f1 >= f2:                         # the peak is in [lo, x2]
            hi, x2, f2 = x2, x1, f1
            x1 = hi - g * (hi - lo)
            f1 = f(x1, *args)
        else:                                # the peak is in [x1, hi]
            lo, x1, f1 = x1, x2, f2
            x2 = lo + g * (hi - lo)
            f2 = f(x2, *args)
        evals += 1
    return (x1, f1, evals) if f1 >= f2 else (x2, f2, evals)
# <<< golden_section


# >>> brent
@njit
def brent(f, lo, hi, args=(), tol=1e-8, maxiter=200):
    """
    Maximise f(x, *args) over x in [lo, hi] by Brent's method: fit a parabola through the best
    three points found so far and jump to its peak; fall back on a golden-section
    step whenever the parabola is untrustworthy (its peak outside the bracket, or
    the step not shrinking). Near a smooth peak the parabolic steps converge much
    faster than golden section. Returns the maximiser, the maximum and the
    number of evaluations. (Brent 1973; the layout follows Press et al.,
    Numerical Recipes, section 10.3, written for maximisation.) f is compiled
    with @njit; for an ordinary Python function call `brent.py_func`.
    """
    cg = (3 - np.sqrt(5)) / 2                # golden-section fraction
    a, b = lo, hi
    x = w = v = a + cg * (b - a)             # x: best, w: second best, v: previous w
    fx = fw = fv = f(x, *args)
    evals = 1
    d = e = 0.0
    for _ in range(maxiter):
        xm = (a + b) / 2
        tol1 = tol * abs(x) + 1e-12
        tol2 = 2 * tol1
        if abs(x - xm) <= tol2 - (b - a) / 2:
            break
        parabolic = False
        if abs(e) > tol1:                    # try a parabola through x, w, v
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2 * (q - r)
            if q > 0:
                p = -p
            q = abs(q)
            if abs(p) < abs(q * e / 2) and p > q * (a - x) and p < q * (b - x):
                e, d = d, p / q
                u = x + d
                if u - a < tol2 or b - u < tol2:
                    d = tol1 if xm >= x else -tol1
                parabolic = True
        if not parabolic:                    # golden-section step into the larger part
            e = a - x if x >= xm else b - x
            d = cg * e
        u = x + d if abs(d) >= tol1 else x + (tol1 if d > 0 else -tol1)
        fu = f(u, *args)
        evals += 1
        if fu >= fx:                         # u is the new best
            if u >= x:
                a = x
            else:
                b = x
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu >= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu >= fv or v == x or v == w:
                v, fv = u, fu
    return x, fx, evals
# <<< brent
