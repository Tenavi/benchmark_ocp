import time

import numpy as np

from optimalcontrol.simulate import integrate
from optimalcontrol.problem import OptimalControlProblem, LinearQuadraticProblem
from optimalcontrol.controls import LinearQuadraticRegulator

from tests._utilities import make_LQ_params


class Garg1dTestProblem(OptimalControlProblem):
    """
    1-dimensional nonlinear test problem with analytical solution from Garg
    (2011). Note the initial condition has a typo, and should be $x(0) = e^2$.
    """
    @staticmethod
    def solution(t):
        t = np.reshape(t, (1, -1))

        a = 1. + np.sqrt(2)
        z = 2. * np.exp(-t * np.sqrt(2.))

        x = np.exp(z)
        u = -a * z
        p = a * np.exp(-z) * z

        return x, p, u

    @property
    def n_states(self):
        return 1

    @property
    def n_controls(self):
        return 1

    @property
    def final_time(self):
        return np.inf

    def sample_initial_conditions(self, n_samples=1, distance=None):
        """
        Generate initial conditions uniformly from a hypercube, or on the
        surface of a hyper-ellipse defined by `self.parameters.Q`.

        Parameters
        ----------
        n_samples : int, default=1
            Number of sample points to generate.
        distance : positive float, optional
            Desired distance of samples from `self.parameters.xf`. If
            `self.parameters.Q` is positive definite, the distance is defined by
            the norm `norm(x) = sqrt(x.T @ Q @ x)`, otherwise uses the l2 norm.

        Returns
        -------
        x0 : (n_states, n_samples) or (n_states,) array
            Samples of the system state, where each column is a different
            sample. If `n_samples==1` then `x0` will be a one-dimensional array.
        """
        x0 = np.full((1, n_samples), np.exp(2.))

        if n_samples == 1:
            return x0[0]

        return x0

    def running_cost(self, x, u):
        x, u, squeeze = self._reshape_inputs(x, u)

        L = (np.log(x) ** 2 + u ** 2) / 2.

        if squeeze:
            return L[0, 0]

        return L[0]

    def running_cost_grad(self, x, u, return_dLdx=True, return_dLdu=True,
                          L0=None):
        x, u, squeeze = self._reshape_inputs(x, u)

        if return_dLdx:
            dLdx = np.log(x) / x
            if squeeze:
                dLdx = dLdx[..., 0]
            if not return_dLdu:
                return dLdx

        if return_dLdu:
            dLdu = u

            if squeeze:
                dLdu = dLdu[..., 0]
            if not return_dLdx:
                return dLdu

        return dLdx, dLdu

    def running_cost_hess(self, x, u, return_dLdx=True, return_dLdu=True,
                          L0=None):
        x, u, squeeze = self._reshape_inputs(x, u)
        x = x.reshape(1, 1, -1)
        u = u.reshape(1, 1, -1)

        if return_dLdx:
            dLdx = (1. - np.log(x)) / (2. * x ** 2)

            if squeeze:
                dLdx = dLdx[..., 0]
            if not return_dLdu:
                return dLdx

        if return_dLdu:
            dLdu = np.full_like(u, 0.5)

            if squeeze:
                dLdu = dLdu[..., 0]
            if not return_dLdx:
                return dLdu

        return dLdx, dLdu

    def dynamics(self, x, u):
        x, u, squeeze = self._reshape_inputs(x, u)

        dxdt = x * (np.log(x) + u)

        if squeeze:
            return dxdt[:, 0]

        return dxdt

    def jac(self, x, u, return_dfdx=True, return_dfdu=True, f0=None):
        x, u, squeeze = self._reshape_inputs(x, u)
        x = x.reshape(1, 1, -1)
        u = u.reshape(1, 1, -1)

        if return_dfdx:
            dfdx = np.log(x) + u + 1.

            if squeeze:
                dfdx = dfdx[..., 0]
            if not return_dfdu:
                return dfdx

        if return_dfdu:
            dfdu = x

            if squeeze:
                dfdu = dfdu[..., 0]
            if not return_dfdx:
                return dfdu

        return dfdx, dfdu

    def hamiltonian_minimizer(self, x, p):
        squeeze = np.ndim(x) < 2

        x = np.reshape(x, (self.n_states, -1))
        p = np.reshape(p, (self.n_states, -1))
        u = -p * x

        if squeeze:
            return u[:, 0]

        return u

    def hamiltonian_minimizer_jac(self, x, p, u0=None):
        squeeze = np.ndim(p) < 2

        dudx = np.reshape(-p, (1, 1, -1))

        if squeeze:
            return dudx[..., 0]

        return dudx


def setup_lqr_test(n_states, n_controls, u_bound=None, seed=None):
    if u_bound is None:
        u_lb, u_ub = None, None
    else:
        u_lb, u_ub = -u_bound, u_bound

    if seed is None:
        seed = int(time.time())

    A, B, Q, R, xf, uf = make_LQ_params(n_states, n_controls, seed=seed)
    ocp = LinearQuadraticProblem(A=A, B=B, Q=Q, R=R, xf=xf, uf=uf,
                                 x0_lb=-1., x0_ub=1., u_lb=u_lb, u_ub=u_ub,
                                 x0_sample_seed=seed + 1)
    lqr = LinearQuadraticRegulator(A=A, B=B, Q=Q, R=R, xf=xf, uf=uf,
                                   u_lb=u_lb, u_ub=u_ub)

    return ocp, lqr


def get_lqr_sol(ocp, lqr, x0, t1, t_eval=None):
    if t_eval is None:
        t_span = [0., t1]
    else:
        t_span = [t_eval[0], t_eval[-1]]

    t, x, _ = integrate(ocp, lqr, x0, t_span, t_eval=t_eval)
    p = 2. * lqr.P @ (x - lqr.xf)
    u = lqr(x)

    return t, x, p, u


def assert_matches_reference(ocp_sol, t, x, u, p=None, v=None,
                             atol=1e-02, rtol=1e-02):
    x_int, u_int, p_int, v_int = ocp_sol(t)

    np.testing.assert_allclose(x_int, x, atol=atol, rtol=rtol)
    np.testing.assert_allclose(u_int, u, atol=atol, rtol=rtol)
    if p is not None:
        np.testing.assert_allclose(p_int, p, atol=atol, rtol=rtol)
    if v is not None:
        np.testing.assert_allclose(v_int, v, atol=atol, rtol=rtol)
