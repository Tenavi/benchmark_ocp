import time

import numpy as np
import pytest

from optimalcontrol.open_loop import indirect

from tests.test_open_loop._utilities import (Garg1dTestProblem,
                                             setup_lqr_test, get_lqr_sol,
                                             assert_matches_reference)


@pytest.mark.parametrize('u_bound', (None, 0.75))
def test_solve_infinite_horizon_lqr(u_bound):
    """
    Basic test of an LQR-controlled linear system. The OCP is solved over an
    approximate infinite horizon and compared with LQR, which is known to be
    optimal. This test implicitly tests `indirect.solve_fixed_time`, since this
    is used for `indirect.solve_infinite_horizon`.
    """
    n_states = 3
    n_controls = 2
    
    t1_init = 10.

    t1_tol = 1e-12

    atol = 0.005
    rtol = 0.005

    ocp, lqr = setup_lqr_test(n_states, n_controls, u_bound=u_bound, seed=123)
    x0 = ocp.sample_initial_conditions(n_samples=1, distance=1.)
    t, x, p, u = get_lqr_sol(ocp, lqr, x0, t1_init)

    start_time = time.time()

    ocp_sol = indirect.solve_infinite_horizon(ocp, t, x, p=p, t1_tol=t1_tol,
                                              max_nodes=1000)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    assert ocp_sol.status == 0
    assert ocp_sol.t[-1] > t1_init
    assert ocp.running_cost(ocp_sol.x, ocp_sol.u)[-1] <= t1_tol

    assert_matches_reference(ocp_sol, t, x, u, atol=atol, rtol=rtol)

    t, x, p, u = get_lqr_sol(ocp, lqr, x0, t1_init, t_eval=ocp_sol.t)

    assert_matches_reference(ocp_sol, t, x, u, p=p if u_bound is None else None,
                             atol=atol, rtol=rtol)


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

    ocp_sol = indirect.solve_infinite_horizon(ocp, t, x, p=p, t1_tol=t1_tol,
                                              max_nodes=1000)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    assert ocp_sol.status == 0
    assert ocp.running_cost(ocp_sol.x, ocp_sol.u)[-1] <= t1_tol

    t = ocp_sol.t
    x, p, u = ocp.solution(t)

    assert_matches_reference(ocp_sol, t, x, u, p=p, atol=atol, rtol=rtol)
