from __future__ import annotations
from functools import reduce
from math import prod
from typing import Callable
import numpy as np
from numpy.typing import NDArray

_ftype = np.float64
_ctype = np.complex128
_Real = NDArray[_ftype]
_Cplx = NDArray[_ctype]
_Guess = Callable[[_Cplx], _Cplx]           # z -> initial u
_Target = Callable[[_Cplx, _Cplx], _Cplx]   # (u, z) -> residual to drive to 0


def _nz(x, eps: _ftype = 1e-300):
    # Clamp magnitudes below `eps` away from zero, for safe division.
    return np.where(np.abs(x) < eps, eps, x)


class EmpiricalEvalDist:
    def __init__(
        self,
        _pdf: Callable[[_Real], _Real] | None = None,
        _Cauchy: Callable[[_Cplx], _Cplx] | None = None,
        _Stransform: Callable[[_Cplx], _Cplx] | None = None,
        atom: _ftype = 0.0,
    ) -> None:
        if _pdf is None and _Cauchy is None and _Stransform is None:
            raise ValueError("provide at least one of the pdf, Cauchy, or S transform")
        self._pdf = _pdf
        self._Cauchy = _Cauchy
        self._Stransform = _Stransform
        self.atom = float(atom)          # point mass at 0 (continuous part has mass 1 - atom)

    def __repr__(self) -> str:
        provided = [n for n, fn in (("pdf", self._pdf), ("Cauchy", self._Cauchy),
                                    ("Stransform", self._Stransform)) if fn is not None]
        return f"EmpiricalEvalDist(from={'+'.join(provided)})"

    def support(self, lo: _ftype = 1e-8, hi: _ftype = 1e5,
                n: int = 6000, rel: _ftype = 1e-6) -> tuple[_ftype, _ftype]:
        # Effective support: the range where the pdf is non-negligible, found by probing
        # a log grid. Subclasses with a closed-form support override this.
        probe = np.geomspace(lo, hi, n)
        p = np.clip(self.pdf(probe), 0.0, None)
        if p.max() <= 0.0:
            return 1e-3, 1e1
        idx = np.where(p > p.max() * rel)[0]
        return float(probe[idx[0]]), float(probe[idx[-1]])

    def pdf(self, x: _Real, eps: _ftype = 1e-7) -> _Real:
        if self._pdf is not None:
            return self._pdf(x)
        Cauchy = self._Cauchy if self._Cauchy is not None else self._Cauchy_from_S
        z = x + 1j * eps
        # density of the continuous part only: remove the atom's atom/z contribution,
        # which would otherwise leak into small x as atom * eps / (pi x^2)
        return (-1.0 / np.pi) * np.imag(Cauchy(z) - self.atom / z)

    def Cauchy(self, z: _Cplx) -> _Cplx:
        if self._Cauchy is not None:
            return self._Cauchy(z)
        if self._pdf is None:
            return self._Cauchy_from_S(z)

        # Otherwise, get Cauchy transform from pdf
        z = np.asarray(z, dtype=_ctype)
        x = np.geomspace(1e-8, 1e8, 30000)
        fx = np.clip(self._pdf(x), 0.0, None)
        G = np.trapezoid(fx / (z.ravel()[:, None] - x), x, axis=1)
        if self.atom:
            G = G + self.atom / _nz(z.ravel())
        return G.reshape(z.shape)

    def Rtransform(self):
            pass

    def Stransform(self, z: _Cplx) -> _Cplx:
        if self._Stransform is not None:
            return self._Stransform(z)
        return self._S_from_Cauchy(z)

    def _S_from_Cauchy(self, z: _Cplx) -> _Cplx:
        # Solve psi(u) = z, psi(u) = Cauchy(1/u)/u - 1, then S(z) = u (1+z)/z.
        def target(u: _Cplx, z: _Cplx) -> _Cplx:
            u = _nz(u)
            return self.Cauchy(1.0 / u) / u - 1.0 - z

        m1 = self._mean()
        return self._invert(z, lambda z: z / m1, target, eps_start=1.0, upper=True,
                            out=lambda u, z, zs: u * (z + 1.0) / zs)

    def _Cauchy_from_S(self, z: _Cplx) -> _Cplx:
        # Solve chi(u) = 1/z, then G(z) = (1+u)/z. 
        def target(u: _Cplx, z: _Cplx) -> _Cplx:
            return self.Stransform(u) * u / (u + 1.0) - 1.0 / _nz(z, 1e-12)

        return self._invert(z, lambda z: 1.0 / z, target, eps_start=10.0, upper=False,
                            out=lambda u, z, zs: (1.0 + u) / zs)

    def _invert(self, z: _Cplx, guess: _Guess, target: _Target, eps_start: _ftype,
                upper: bool, out: Callable) -> _Cplx:
        # Root-find u, then map it to the output transform in extended precision.
        z_flat = np.atleast_1d(z).ravel()
        u = self._finding_function_inverse(z_flat, guess, target,
                                           eps_start=eps_start, upper=upper)
        u_ld = u.astype(np.clongdouble)
        z_ld = z_flat.astype(np.clongdouble)
        res = out(u_ld, z_ld, _nz(z_ld, 1e-12))
        return res.reshape(z.shape)

    def _finding_function_inverse(self, z: _Cplx, guess: _Guess, target: _Target,
                                  tol: _ftype = 1e-14, max_iter: int = 100,
                                  eps_start: _ftype = 10.0, upper: bool = False) -> _Cplx:
        # Newton's method with imaginary-part homotopy: solve at large Im z first, then
        # walk down to the requested line, carrying the root as the seed.
        z_real = np.real(z)
        eps_target = np.fmax(np.abs(np.imag(z)), 1e-7)
        eps_start = max(float(eps_start), float(eps_target.max()))   # start above the data
        ratio = 10 ** 0.5
        eps_steps = max(int(np.ceil(np.log10(eps_start / eps_target.min()) / np.log10(ratio))) + 1, 2)
        eps_sequence = np.geomspace(eps_start, eps_target, num=eps_steps)

        u = self._project(guess(z_real + 1j * eps_sequence[0]), upper)
        for eps in eps_sequence:
            z_i = z_real + 1j * eps
            converged = np.zeros(len(z), dtype=bool)
            for _ in range(max_iter):
                active = ~converged
                if not np.any(active):
                    break
                u_a, z_a = u[active], z_i[active]
                u_new, f, f_new = self._newton_step_batch(u_a, z_a, target, upper)
                u_new = self._backtrack_batch(u_a, u_new, f, f_new, z_a, target, upper)
                converged[active] = np.abs(u_new - u_a) < tol * np.maximum(1.0, np.abs(u_a))
                u[active] = u_new
        return u

    def _newton_step_batch(self, u: _Cplx, z: _Cplx, target: _Target, upper: bool = False):
        f = target(u, z)
        h = 1e-6 * (np.abs(u) + 1.0)
        df = _nz((target(u + h, z) - f) / h, 1e-30)

        step = f / df
        scale = np.minimum(1.0, 0.5 * (np.abs(u) + 1.0) / (np.abs(step) + 1e-300)) # If "step" is too large, then step * scale = 0.5 * (|u|+1.0); Otherwise, step * scale = step.
        u_new = self._project(np.where(np.isfinite(u - step * scale), u - step * scale, u), upper) # reject inf and keep u_new on the "upper" plane
        return u_new, f, target(u_new, z)

    def _backtrack_batch(self, u: _Cplx, u_new: _Cplx, f: _Cplx, f_new: _Cplx,
                         z: _Cplx, target: _Target, upper: bool = False):
        alpha = np.ones(len(u), dtype=_ftype)
        thresh = np.abs(f) * 1.1
        for _ in range(20):
            needs_bt = np.abs(f_new) > thresh
            if not (np.any(needs_bt) and np.any(alpha > 1e-8)):
                break
            alpha[needs_bt] *= 0.5
            u_try = self._project(u + alpha * (u_new - u), upper)
            f_try = target(u_try, z)
            improved = np.abs(f_try) < np.abs(f_new)
            u_new = np.where(improved, u_try, u_new)
            f_new = np.where(improved, f_try, f_new)
        return u_new

    @staticmethod
    def _project(u: _Cplx, upper: bool) -> _Cplx:
        wrong = np.imag(u) < 0.0 if upper else np.imag(u) > 0.0
        return np.where(wrong, np.conj(u), u)

    def _mean(self) -> _ftype:
        if getattr(self, "_mean_cache", None) is None:
            t = np.linspace(1e-4, np.pi / 2 - 1e-4, 20000)
            x, dx_dt = np.tan(t), 1.0 / np.cos(t) ** 2
            m = float(np.trapezoid(x * self.pdf(x) * dx_dt, t))
            self._mean_cache = m if (np.isfinite(m) and m > 0.0) else 1.0
        return self._mean_cache


class MarchenkoPastur(EmpiricalEvalDist):
    def __init__(self, lam: _ftype, sig: _ftype = 1.0):
        if lam <= 0:
            raise ValueError(f"lambda must be positive, got {lam}")
        if sig <= 0:
            raise ValueError(f"sigma must be positive, got {sig}")
        self.lam = lam
        self.sig = sig
        self.lam_plus = sig ** 2 * (1.0 + np.sqrt(lam)) ** 2
        self.lam_minus = sig ** 2 * (1.0 - np.sqrt(lam)) ** 2
        self.atom = max(0.0, 1.0 - 1.0 / lam)

    def __repr__(self) -> str:
        atom = f", point_mass_at_0={self.atom:.4f}" if self.atom > 0 else ""
        return (f"MarchenkoPastur(lambda={self.lam}, sigma={self.sig}, "
                f"support=[{self.lam_minus:.4f}, {self.lam_plus:.4f}]{atom})")

    def support(self) -> tuple[_ftype, _ftype]:
        return (self.lam_minus, self.lam_plus)

    def pdf(self, x: _Real) -> _Real:
        x = np.atleast_1d(np.asarray(x, dtype=_ftype))
        out = np.zeros_like(x)
        m = (x > self.lam_minus) & (x <= self.lam_plus) & (x > 0)
        xm = x[m]
        out[m] = np.sqrt((self.lam_plus - xm) * (xm - self.lam_minus)) / (2.0 * np.pi * self.sig ** 2 * self.lam * xm)
        return out.reshape(x.shape)

    def Cauchy(self, z: _Cplx) -> _Cplx:
        z = np.asarray(z, dtype=_ctype)
        imz = np.where(np.abs(np.imag(z)) < 1e-14, 1e-14, np.imag(z))
        z = np.real(z) + 1j * imz
        s2 = self.sig ** 2
        root = np.sqrt((z - s2 * (1.0 + self.lam)) ** 2 - 4.0 * self.lam * s2 ** 2)
        num0 = z - s2 * (1.0 - self.lam)
        den = _nz(2.0 * self.lam * z * s2)
        g_plus, g_minus = (num0 + root) / den, (num0 - root) / den
        return np.where(np.imag(g_plus) * imz <= 0.0, g_plus, g_minus) # Make sure that Im G * Im z <= 0. 

    def Rtransform(self, z: _Cplx) -> _Cplx:
        return self.sig ** 2 / (1.0 - self.sig ** 2 * self.lam * z)

    def Stransform(self, z: _Cplx) -> _Cplx:
        return 1.0 / (1.0 + self.lam * z) / self.sig ** 2


def free_multiplicative_convolution(dist1: EmpiricalEvalDist, dist2: EmpiricalEvalDist) -> EmpiricalEvalDist:
    # eta-transform subordination (Biane / Belinschi-Bercovici): get the product's
    # Cauchy transform DIRECTLY from the operands' Cauchy transforms via a globally
    # convergent fixed point -- no S-transform inversion, no nested root finding, so
    # mixing with classical convolution stays fast and operand atoms carry through.
    #     eta_mu(z) = 1 - z / G_mu(1/z)
    #     w <- (w / A) eta_nu(A / w),  A = eta_mu(z w)          (Denjoy-Wolff)
    #     G_prod(s) = 1 / (s (1 - eta_mu(z w*))),   z = 1/s
    def eta(dist: EmpiricalEvalDist, z: _Cplx) -> _Cplx:
        z = _nz(np.asarray(z, dtype=_ctype))
        return 1.0 - z / _nz(dist.Cauchy(1.0 / z))

    def eta_prod(z: _Cplx, tol: _ftype = 1e-13, max_iter: int = 1000) -> _Cplx:
        z = np.asarray(z, dtype=_ctype).ravel()
        w = np.ones_like(z)
        for _ in range(max_iter):
            A = eta(dist1, z * w)
            w_new = (w / _nz(A)) * eta(dist2, _nz(A) / _nz(w))
            w_new = np.where(np.isfinite(w_new), w_new, w)
            if np.max(np.abs(w_new - w)) < tol * (1.0 + np.max(np.abs(w_new))):
                w = w_new
                break
            w = w_new
        return eta(dist1, z * w)

    def Cauchy_prod(s: _Cplx) -> _Cplx:
        s = np.asarray(s, dtype=_ctype)
        s_safe = _nz(s.ravel())
        return (1.0 / _nz(s_safe * (1.0 - eta_prod(1.0 / s_safe)))).reshape(s.shape)

    atom = max(getattr(dist1, "atom", 0.0), getattr(dist2, "atom", 0.0))
    return EmpiricalEvalDist(
        _Cauchy=Cauchy_prod,
        _Stransform=lambda z: dist1.Stransform(z) * dist2.Stransform(z),
        atom=atom,
    )


def redimension(dist: EmpiricalEvalDist, n_from: int, n_to: int) -> EmpiricalEvalDist:
    if n_from == n_to:
        return dist
    r = n_from / n_to
    atom = 1.0 - r * (1.0 - dist.atom)
    if atom < -1e-9:
        raise ValueError(f"cannot fit the non-zero spectrum of a {n_from}-dim law into {n_to} dims")
    return EmpiricalEvalDist(
        _pdf=lambda x: r * dist.pdf(x),
        _Cauchy=lambda z: r * dist.Cauchy(z) + (1.0 - r) / _nz(np.asarray(z, dtype=_ctype)),
        atom=max(atom, 0.0),
    )


def classical_multiplicative_convolution(dist1: EmpiricalEvalDist, dist2: EmpiricalEvalDist) -> EmpiricalEvalDist:
    # log-domain (multiplicative) convolution via FFT, built once and cached (grid,
    # pdfs, and FFTs do not depend on the query points).
    cache: dict = {}

    def build() -> tuple[_Real, _Real]:
        lo1, hi1 = dist1.support()
        lo2, hi2 = dist2.support()
        lo, hi = max(1e-8, lo1 * lo2 * 0.5), min(1e6, hi1 * hi2 * 2.0)     # product support + margin

        n = 20000
        conv_len = 2 * n - 1
        t_log = np.log(np.geomspace(lo, hi, n))
        dt_log = t_log[1] - t_log[0]
        f = np.clip(dist1.pdf(np.exp(t_log)), 0.0, None) * np.exp(t_log)
        g = np.clip(dist2.pdf(np.exp(t_log)), 0.0, None) * np.exp(t_log)

        conv = np.fft.irfft(np.fft.rfft(f, n=conv_len) * np.fft.rfft(g, n=conv_len), n=conv_len) * dt_log
        t_out = np.exp(np.linspace(2.0 * t_log[0], 2.0 * t_log[-1], conv_len))
        return t_out, np.clip(conv, 0.0, None) / t_out

    def pdf_prod(x: _Real) -> _Real:
        if not cache:
            cache["t"], cache["v"] = build()
        return np.interp(x, cache["t"], cache["v"], left=0.0, right=0.0)

    a1, a2 = getattr(dist1, "atom", 0.0), getattr(dist2, "atom", 0.0)
    return EmpiricalEvalDist(_pdf=pdf_prod, atom=a1 + a2 - a1 * a2)


class _Module:
    dist: EmpiricalEvalDist
    first_k: int
    last_k: int
    first_in: list
    last_out: list


class Neuron(_Module):
    def __init__(self, d_in, d_out, sig=1.0):
        self.d_in, self.d_out, self.sig = int(d_in), int(d_out), sig
        self.dist = MarchenkoPastur(self.d_out / self.d_in, sig)
        self.first_k = self.last_k = 1
        self.first_in = [self.d_in]
        self.last_out = [self.d_out]


def _check_series(a: _Module, b: _Module):
    """Series composition a -> b joins a's right boundary to b's left boundary by a
    complete bipartite graph whose edges all carry the same dim-d space. Valid when:
      (1) each boundary layer is uniform -- all of a's last-layer neurons share one
          output dim, and all of b's first-layer neurons share one input dim; and
      (2) the total interface dimensions match. Stacking is multiplicative (parallel =
          tensor), so a presents prod(a.last_out) on its right while b expects
          prod(b.first_in) on its left; these must be equal (i.e. D_out^p == D_in^q).
    """
    if len(set(a.last_out)) != 1:
        raise ValueError(f"last-layer output dims must be equal, got {a.last_out}")
    if len(set(b.first_in)) != 1:
        raise ValueError(f"first-layer input dims must be equal, got {b.first_in}")
    d_out, d_in = prod(a.last_out), prod(b.first_in)
    if d_out != d_in:
        raise ValueError(
            f"interface dim mismatch: a outputs {d_out} (={a.last_out[0]}^{a.last_k}) "
            f"but b expects {d_in} (={b.first_in[0]}^{b.first_k})")


class Series(_Module):
    def __new__(cls, *items, sig=1.0):
        # on the abstract neuron `u` (inside `infer`) only record the structure
        if any(isinstance(x, _Sym) for x in items):
            return _Sym("ser", items)
        return super().__new__(cls)

    def __init__(self, *items, sig=1.0):
        if all(isinstance(x, int) for x in items):
            if len(items) < 2:
                raise ValueError("need at least two connecting dims")
            mods = [Neuron(items[i], items[i + 1], sig) for i in range(len(items) - 1)]
        elif all(isinstance(x, _Module) for x in items):
            mods = list(items)
        else:
            raise TypeError("Series args must be all ints or all modules")


        dist = mods[0].dist
        for a, b in zip(mods, mods[1:]):
            _check_series(a, b)
            n, n_out = prod(a.last_out), prod(b.last_out)
            on_interface = free_multiplicative_convolution(dist, redimension(b.dist, n_out, n))
            dist = redimension(on_interface, n, n_out)

        self.dist = dist
        self.first_k, self.first_in = mods[0].first_k, mods[0].first_in
        self.last_k, self.last_out = mods[-1].last_k, mods[-1].last_out


class Parallel(_Module):
    def __new__(cls, *modules):
        # on the abstract neuron `u` (inside `infer`) only record the structure
        if any(isinstance(m, _Sym) for m in modules):
            return _Sym("par", modules)
        return super().__new__(cls)

    def __init__(self, *modules):
        if len(modules) < 2 or not all(isinstance(m, _Module) for m in modules):
            raise TypeError("Parallel needs >= 2 modules (Neuron/Series/Parallel)")

        self.dist = reduce(classical_multiplicative_convolution, (m.dist for m in modules))
        self.first_k = sum(m.first_k for m in modules)
        self.last_k = sum(m.last_k for m in modules)
        self.first_in = [x for m in modules for x in m.first_in]
        self.last_out = [x for m in modules for x in m.last_out]


class _Sym:
    """Structure-only node for a symbolic series-parallel expression over an abstract
    neuron `u`. Carries no distribution; `infer` assigns concrete dims/laws afterward.
    Built by calling Series(...) / Parallel(...) on `u`.
    """
    def __init__(self, kind: str, children=()):    # kind in {'leaf', 'ser', 'par'}
        self.kind, self.children = kind, list(children)


def _fresh(node: _Sym) -> _Sym:
    # Structural copy that mints a new leaf per visit, so every occurrence of `u`
    # (and every repeated subtree) becomes an independent neuron.
    if node.kind == "leaf":
        return _Sym("leaf")
    return _Sym(node.kind, [_fresh(c) for c in node.children])


def _analyze(node: _Sym):
    # Set each leaf's in_deg / out_deg (# neurons on its left / right) and return the
    # node's (left_boundary, right_boundary) as lists of leaves. A free side keeps the
    # default degree 1; a series junction overwrites the touched boundary once.
    if node.kind == "leaf":
        node.in_deg = node.out_deg = 1
        return [node], [node]
    bounds = [_analyze(c) for c in node.children]
    if node.kind == "par":
        return [x for lb, _ in bounds for x in lb], [x for _, rb in bounds for x in rb]
    for (_, ra), (lb, _) in zip(bounds, bounds[1:]):
        for leaf in ra:            # left block's right boundary -> next block's first layer
            leaf.out_deg = len(lb)
        for leaf in lb:            # next block's left boundary -> left block's last layer
            leaf.in_deg = len(ra)
    return bounds[0][0], bounds[-1][1]


def _flatten(node: _Sym, kind: str):
    # Collapse nested nodes of one kind (series and parallel are associative) into their
    # non-`kind` parts, so a chain becomes a single Series/Parallel call.
    if node.kind != kind:
        return [node]
    return [p for c in node.children for p in _flatten(c, kind)]


def _build(node: _Sym, d: int, sig: _ftype) -> _Module:
    # Turn the analyzed tree into concrete modules: each leaf becomes a neuron whose
    # dims follow the d^(degree) rule.
    if node.kind == "leaf":
        return Neuron(d ** node.in_deg, d ** node.out_deg, sig)
    mods = [_build(p, d, sig) for p in _flatten(node, node.kind)]
    return Series(*mods) if node.kind == "ser" else Parallel(*mods)


def infer(network, d: int, sig: _ftype = 1.0):
    """Concrete _Module for a series-parallel `network`, given the integer `d`, the
    dimension of the vector space carried by each connecting edge.

    `network` is either a _Module (returned as-is) or a callable u -> expression written
    with Series(...) / Parallel(...), e.g. ``lambda u: Parallel(Series(u, u), u)``.
    Each neuron's dimensions are inferred from topology: a neuron wired to k neurons on
    its left and l on its right is ``d**k -> d**l`` (a free outer-boundary side counts as
    one channel, d**1). So series/parallel fan-in and fan-out bend each neuron's
    Marchenko-Pastur ratio away from 1.
    """
    if isinstance(network, _Module):
        return network
    ast = network(_Sym("leaf"))
    if not isinstance(ast, _Sym):
        raise TypeError("network(u) must be built from Series(...) and Parallel(...)")
    ast = _fresh(ast)
    _analyze(ast)
    return _build(ast, d, sig)
