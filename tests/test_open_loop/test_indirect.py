import time

import numpy as np
import pytest

from optimalcontrol.open_loop import indirect

from tests.test_open_loop._utilities import (Garg1dTestProblem,
                                             setup_lqr_test, get_lqr_sol,
                                             assert_matches_reference)


@pytest.mark.parametrize('u_bound', (None, 0.5))
@pytest.mark.parametrize('zeta', [-0.2, 0.4])
def test_solve_infinite_horizon_lqr(u_bound, zeta, wn=1., r=1.):
    """
    Basic test of an LQR-controlled linear system. The OCP is solved over an
    approximate infinite horizon and compared with LQR, which is known to be
    optimal. This test implicitly tests `indirect.solve_fixed_time`, since this
    is used for `indirect.solve_infinite_horizon`.
    """
    t1_init = 10.

    t1_tol = 1e-12

    atol = 1e-03
    rtol = 1e-03

    ocp, lqr = setup_lqr_test(wn, zeta, r, u_bound=u_bound, seed=1234)
    x0 = ocp.sample_initial_conditions(n_samples=1, distance=1.)
    t, x, p, u = get_lqr_sol(ocp, lqr, x0, t1_init)

    start_time = time.time()

    ocp_sol = indirect.solve_infinite_horizon(ocp, t, x, p=p, t1_tol=t1_tol)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    assert ocp_sol.status == 0
    assert ocp_sol.t[-1] >= t1_init
    assert ocp.running_cost(ocp_sol.x, ocp_sol.u)[-1] <= t1_tol

    assert_matches_reference(ocp, ocp_sol, t, x, u,
                             p_ref=p if u_bound is None else None,
                             atol=atol, rtol=rtol)

    flag, _ = ocp_sol.check_hamiltonian_converged(ocp.hamiltonian, atol)

    assert flag


def test_solve_analytical_1d():
    """
    Solve nonlinear infinite horizon problem from Garg (2011) with known
    solution.
    """
    ocp = Garg1dTestProblem()

    t1_init = 5.

    t1_tol = 1e-10

    atol = 1e-05
    rtol = 1e-05

    t = np.linspace(0., t1_init)

    # Exact solution as guess
    x, p, u = ocp.solution(t)

    start_time = time.time()

    ocp_sol = indirect.solve_infinite_horizon(ocp, t, x, p=p, t1_tol=t1_tol)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    assert ocp_sol.status == 0
    assert ocp.running_cost(ocp_sol.x, ocp_sol.u)[-1] <= t1_tol

    t = ocp_sol.t
    x, p, u = ocp.solution(t)

    assert_matches_reference(ocp, ocp_sol, t, x, u,
                             p_ref=p, atol=atol, rtol=rtol)

    flag, _ = ocp_sol.check_hamiltonian_converged(ocp.hamiltonian, atol)

    assert flag
