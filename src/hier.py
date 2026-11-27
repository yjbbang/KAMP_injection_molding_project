"""Shot-cavity hierarchical model with monotone deviation hinges.

A shot i yields two parts (LH, RH). Its machine readings are shared, so a
part fails either because the *process* deviated (shot level) or because its
*cavity* produced a defect the machine never saw (side level):

    P(part fails | shot i, side s) = 1 - (1 - pi_i) * (1 - q_is)

    pi_i  = sigmoid( a + sum_k w_k * softplus(|z_ik| - tau_k) + u . c_i ),  w_k >= 0
    q_is  = sigmoid( b_s + v_s . c_i )

z_ik is the robust within-session deviation of reading k (MAD units), c_i the
context (log pause before the shot, position in session). Risk from a
deviation can only grow once it passes the learned threshold tau_k, so the
shot term stays monotone and reads as a rule ("filling time more than tau MADs
off the running median"). Fitted by maximum likelihood over parts with
analytic gradients and bounded L-BFGS (weights in [e^-8, e^3], thresholds in
[0.5, 20] MADs); only numpy and scipy are needed.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

EPS = 1e-9


def softplus(x):
    return np.logaddexp(0.0, x)


class ShotCavityModel:
    def __init__(self, z_cols, ctx_cols, l2=1e-3, tau_init=3.0, use_process=True, use_cavity=True, seed=0, ctx_prior=None, n_groups=2, group_names=("LH", "RH")):
        """ctx_prior: optional {ctx_name: value}; the L2 penalty then shrinks that
        context coefficient toward the value instead of toward 0. Used to anchor
        the process term on the label-free deviation score (coefficient 1)."""
        self.z_cols, self.ctx_cols = list(z_cols), list(ctx_cols)
        self.l2, self.tau_init, self.seed = l2, tau_init, seed
        self.use_process, self.use_cavity = use_process, use_cavity
        self.ctx_prior = ctx_prior or {}
        self.n_groups, self.group_names = n_groups, list(group_names)

    # ---- parameters: a | omega(k) | t(k) | u(c) | b(G) | v(G*c) ------------
    def _unpack(self, th):
        k, c, G = len(self.z_cols), len(self.ctx_cols), self.n_groups
        i = 0
        a = th[i]; i += 1
        w = np.exp(th[i:i + k]); i += k
        tau = np.exp(th[i:i + k]); i += k
        u = th[i:i + c]; i += c
        b = th[i:i + G]; i += G
        v = th[i:i + G * c].reshape(G, c)
        return a, w, tau, u, b, v

    def _forward(self, th, Z, C, side):
        a, w, tau, u, b, v = self._unpack(th)
        h = softplus(np.abs(Z) - tau)                       # (n, k)
        s_pi = a + h @ w + C @ u
        s_q = b[side] + (C * v[side]).sum(1)
        pi = expit(s_pi) if self.use_process else np.zeros(len(Z))
        q = expit(s_q) if self.use_cavity else np.zeros(len(Z))
        return pi, q, 1 - (1 - pi) * (1 - q), h

    def _objective(self, th, Z, C, side, y):
        a, w, tau, u, b, v = self._unpack(th)
        pi, q, p, h = self._forward(th, Z, C, side)
        p = np.clip(p, EPS, 1 - EPS)
        n = len(y)
        nll = -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()
        u0 = np.array([self.ctx_prior.get(c, 0.0) for c in self.ctx_cols])
        reg = self.l2 * (w @ w + (u - u0) @ (u - u0) + (v * v).sum())
        # gradients
        dp = (p - y) / (p * (1 - p)) / n                       # dL/dp
        g_spi = dp * (1 - q) * pi * (1 - pi) if self.use_process else np.zeros(n)
        g_sq = dp * (1 - pi) * q * (1 - q) if self.use_cavity else np.zeros(n)
        k, c = len(self.z_cols), len(self.ctx_cols)
        ga = g_spi.sum()
        gw = h.T @ g_spi                                        # dL/dw
        gomega = gw * w + 2 * self.l2 * w * w                   # chain through w=exp(omega), plus reg
        sig = expit(np.abs(Z) - tau)                            # d softplus
        gtau = -(sig * w).T @ g_spi
        gt = gtau * tau
        gu = C.T @ g_spi + 2 * self.l2 * (u - u0)
        G = self.n_groups
        gb = np.array([g_sq[side == g].sum() for g in range(G)])
        gv = np.vstack([C[side == g].T @ g_sq[side == g] for g in range(G)]) + 2 * self.l2 * v
        grad = np.concatenate([[ga], gomega, gt, gu, gb, gv.ravel()])
        return nll + reg, grad

    def fit(self, Z, C, side, y):
        Z, C, side, y = (np.asarray(Z, float), np.asarray(C, float), np.asarray(side, int), np.asarray(y, float))
        k, c, G = len(self.z_cols), len(self.ctx_cols), self.n_groups
        base = float(np.clip(y.mean(), 1e-4, 0.5))
        logit = np.log(base / (1 - base))
        rng = np.random.default_rng(self.seed)
        u0 = np.array([self.ctx_prior.get(cn, 0.0) for cn in self.ctx_cols])
        th0 = np.concatenate([[logit - 1.0], np.full(k, -2.0) + 0.01 * rng.standard_normal(k),
                              np.full(k, np.log(self.tau_init)), u0, np.full(G, logit), np.zeros(G * c)])
        bounds = ([(-15, 5)] + [(-8, 3)] * k + [(np.log(0.5), np.log(20.0))] * k + [(-5, 5)] * c
                  + [(-12, 3)] * G + [(-5, 5)] * (G * c))
        res = minimize(self._objective, th0, args=(Z, C, side, y), jac=True, method="L-BFGS-B",
                       bounds=bounds, options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-8})
        self.theta_, self.converged_, self.loss_ = res.x, bool(res.success), float(res.fun)
        return self

    def predict_parts(self, Z, C, side):
        pi, q, p, _ = self._forward(self.theta_, np.asarray(Z, float), np.asarray(C, float), np.asarray(side, int))
        return {"p": p, "process": pi, "cavity": q}

    def predict_shot(self, Z, C, groups=(0, 1)):
        """P(at least one of the shot's parts fails); `groups` are the cavity
        indices of that shot's parts (a product's LH and RH)."""
        n = len(Z)
        keep = np.ones(n)
        for g in groups:
            keep *= 1 - self.predict_parts(Z, C, np.full(n, g, int))["p"]
        return 1 - keep

    def rules(self):
        a, w, tau, u, b, v = self._unpack(self.theta_)
        return {"intercept": float(a), "weights": dict(zip(self.z_cols, w.round(3))),
                "thresholds_MAD": dict(zip(self.z_cols, tau.round(2))),
                "context": dict(zip(self.ctx_cols, u.round(3))),
                "cavity_bias": {nm: float(b[g]) for g, nm in enumerate(self.group_names)},
                "cavity_context": {nm: dict(zip(self.ctx_cols, v[g].round(3))) for g, nm in enumerate(self.group_names)}}
