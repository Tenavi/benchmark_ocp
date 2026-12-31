import time

import numpy as np
import pytest

from optimalcontrol.open_loop import direct
from optimalcontrol.simulate._ivp import solve_ivp

from tests.test_open_loop._utilities import (Garg1dTestProblem,
                                             setup_lqr_test, get_lqr_sol,
                                             assert_matches_reference)


_test_time_maps = (direct.time_maps.TimeMapRational,
                   direct.time_maps.TimeMapLog,
                   direct.time_maps.TimeMapLog2)

_seed = 1234


@pytest.mark.parametrize('u_bound', (None, 0.5))
@pytest.mark.parametrize('zeta', [-0.2, 0.4])
@pytest.mark.parametrize('order', ('C', 'F'))
@pytest.mark.parametrize('n_nodes', (36, 37))
@pytest.mark.parametrize('time_map', _test_time_maps[:1])
def test_solve_infinite_horizon_lqr_single(u_bound, zeta, order, n_nodes,
                                           time_map):
    """
    Basic test of an LQR-controlled linear system. The OCP is solved over an
    approximate infinite horizon and compared with LQR, which is known to be
    optimal.
    """
    wn = 1.
    r = 1.

    t1 = 20.

    atol = 5e-02
    rtol = 5e-02

    ocp, lqr = setup_lqr_test(wn, zeta, r, u_bound=u_bound, seed=_seed)
    x0 = ocp.sample_initial_conditions(n_samples=1, distance=1.)
    t, x, p, u = get_lqr_sol(ocp, lqr, x0, t1)

    start_time = time.time()

    kwargs = {'n_nodes': n_nodes, 'reshape_order': order, 'time_map': time_map}

    ocp_sol = direct.solve._solve_infinite_horizon(ocp, t, x, u, **kwargs)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    assert ocp_sol.status == 0
    assert_matches_reference(ocp, ocp_sol, t, x, u,
                             p_ref=p if u_bound is None else None,
                             atol=atol, rtol=rtol)

    flag, H = ocp_sol.check_hamiltonian_converged(ocp.hamiltonian, atol)

    # assert flag

    J = ocp.total_cost(ocp_sol.t, ocp_sol.x, ocp_sol.u)
    J_ref = ocp.total_cost(t, x, u)

    return

    from matplotlib import pyplot as plt

    plt.figure()

    plt.plot(ocp_sol.t[ocp_sol.t < t1], J[ocp_sol.t < t1])
    plt.plot(t, J_ref)

    plt.title(f"u_bound = {u_bound}, time_map = {str(type(time_map()))[-20:]}")

    plt.show()


@pytest.mark.parametrize('u_bound', (None, .75))
@pytest.mark.parametrize('order', ('C', 'F'))
@pytest.mark.parametrize('n_nodes', (36, 37))
@pytest.mark.parametrize('time_map', _test_time_maps)
@pytest.mark.parametrize('time_scale', (0.55, 1.23))
def test_solve_infinite_horizon_lqr_time_scale(u_bound, order, n_nodes,
                                               time_map, time_scale):
    """Verify that solving the LQR problem with different time scaling produces
    the same result."""
    n_states = 3
    n_controls = 2

    t1 = 20.

    kwargs = {'n_nodes': n_nodes, 'reshape_order': order, 'time_map': time_map}

    atol = 0.05
    rtol = 0.05

    ocp, lqr = setup_lqr_test(n_states, n_controls, u_bound=u_bound, seed=_seed)
    x0 = ocp.sample_initial_conditions(n_samples=1, distance=1.)
    t, x, p, u = get_lqr_sol(ocp, lqr, x0, t1)

    base_ocp_sol = direct.solve._solve_infinite_horizon(ocp, t, x, u, **kwargs)

    assert base_ocp_sol.status == 0
    assert_matches_reference(base_ocp_sol, t, x, u,
                             p=p if u_bound is None else None,
                             atol=atol, rtol=rtol)

    scaled_ocp_sol = direct.solve._solve_infinite_horizon(ocp, t, x, u,
                                                          time_scale=time_scale,
                                                          **kwargs)

    assert scaled_ocp_sol.status == 0
    assert_matches_reference(scaled_ocp_sol, base_ocp_sol.t, base_ocp_sol.x,
                             base_ocp_sol.u, p=base_ocp_sol.p, v=base_ocp_sol.v,
                             atol=atol, rtol=rtol)

    np.testing.assert_allclose(scaled_ocp_sol.t, base_ocp_sol.t / time_scale)


@pytest.mark.parametrize('order', ('C', 'F'))
@pytest.mark.parametrize('n_nodes', (30, 31))
@pytest.mark.parametrize('time_map', _test_time_maps[1:])
@pytest.mark.parametrize('time_scale', (0.9, 1.0, 1.1))
def test_solve_analytical_1d_time_map(order, n_nodes, time_map, time_scale):
    """
    Solve nonlinear infinite horizon problem from Garg (2011) with known
    solution and compare solutions between time mappings.
    """
    ocp = Garg1dTestProblem()

    kwargs = {'n_nodes': n_nodes, 'reshape_order': order,
              'time_scale': time_scale}

    atol = 5e-03
    rtol = 5e-03

    t = np.linspace(0., 10.)

    # Exact solution as guess
    x, p, u = ocp.solution(t)

    start_time = time.time()

    base_ocp_sol = direct.solve._solve_infinite_horizon(
        ocp, t, x, u, time_map=_test_time_maps[0], **kwargs)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    assert base_ocp_sol.status == 0
    assert_matches_reference(base_ocp_sol, t, x, u, p=p,
                             atol=atol, rtol=rtol)

    start_time = time.time()

    ocp_sol = direct.solve._solve_infinite_horizon(
        ocp, t, x, u, time_map=time_map, **kwargs)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    # Don't compare value function approximation, since there's some additional
    # (small) error here
    assert ocp_sol.status == 0
    assert_matches_reference(ocp_sol, base_ocp_sol.t, base_ocp_sol.x,
                             base_ocp_sol.u, p=base_ocp_sol.p,
                             atol=atol, rtol=rtol)


@pytest.mark.parametrize('t1_tol', ('easy', 'strict'))
def test_open_loop_dynamics_and_events(t1_tol):
    n_states = 3
    n_controls = 2
    u_bound = 0.75

    t1 = 10.

    interp_tol = 0.1

    ocp, lqr = setup_lqr_test(n_states, n_controls, u_bound=u_bound, seed=_seed)
    x0 = ocp.sample_initial_conditions(n_samples=1, distance=1.)
    t, x, p, u = get_lqr_sol(ocp, lqr, x0, t1)

    ocp_sol = direct.solve._solve_infinite_horizon(ocp, t, x, u)

    # To make an easy convergence tolerance, set the limit to be the optimal
    # running cost close to the start of the trajectory
    L0 = ocp.running_cost(x0, u[:, 0])
    if t1_tol == 'easy':
        t1_tol_num = L0 * 1e-01
    elif t1_tol == 'strict':
        t1_tol_num = L0 * 1e-04
    else:
        raise NotImplementedError

    f, converge_event, interp_event = direct.solve._setup_open_loop(
        ocp, t1_tol_num, interp_tol)

    assert converge_event.terminal
    assert converge_event.direction < 0
    assert interp_event.terminal
    assert interp_event.direction > 0

    # Make sure we start in the correct place
    assert converge_event(0., x0, ocp_sol) > 0.
    assert interp_event(0., x0, ocp_sol) < 0.

    ode_sol = solve_ivp(f, [0., ocp_sol.t[-1]], x0, exact_event_times=True,
                        events=(converge_event, interp_event), args=(ocp_sol,))

    converge_event = converge_event(ode_sol.t, ode_sol.y, ocp_sol)
    interp_event = interp_event(ode_sol.t, ode_sol.y, ocp_sol)

    if t1_tol == 'easy':
        # The solution's running cost should converge before interpolation error
        # takes over
        assert ode_sol.t_events[0].size == 1
        np.testing.assert_allclose(converge_event[-1], 0., atol=1e-12)
        assert interp_event[-1] < 0.
    else:
        # The interpolation error should be unacceptably large before the
        # running cost is small enough
        assert ode_sol.t_events[1].size == 1
        np.testing.assert_allclose(interp_event[-1], 0., atol=1e-12)
        assert converge_event[-1] > 0.


def test_get_next_segment_guess():
    rng = np.random.default_rng()

    n_states = 3
    n_controls = 2
    u_bound = 0.75

    ocp, lqr = setup_lqr_test(n_states, n_controls, u_bound=u_bound, seed=_seed)
    x0 = ocp.sample_initial_conditions(n_samples=1, distance=1.)
    t, x, p, u = get_lqr_sol(ocp, lqr, x0, 10.)

    sol = direct.solve._solve_infinite_horizon(ocp, t, x, u)

    def common_asserts(t1):
        idx = sol.t >= t1
        x1 = rng.normal(size=(n_states,))
        u1 = sol(t1, return_x=False, return_p=False, return_v=False)

        t, x, u = direct.solve._get_next_segment_guess(sol, t1, x1)

        t_ref = sol.t[idx] - t1 + 1e-07

        np.testing.assert_allclose(t[0], 0., atol=1e-14)
        np.testing.assert_allclose(t[1:], t_ref, atol=1e-14)
        np.testing.assert_allclose(x[:, 0], x1, atol=1e-14)
        np.testing.assert_allclose(x[:, 1:], sol.x[:, idx], atol=1e-14)
        np.testing.assert_allclose(u[:, 0], u1, atol=1e-14)
        np.testing.assert_allclose(u[:, 1:], sol.u[:, idx], atol=1e-14)

    for t1 in (0., sol.t[6], sol.t[7:9].mean(), sol.t[-2]):
        common_asserts(t1)

    # All of these should be the same by construction
    x1 = rng.normal(size=(n_states,))
    guess1 = direct.solve._get_next_segment_guess(sol, sol.t[-2], x1)
    guess2 = direct.solve._get_next_segment_guess(sol, sol.t[-1], x1)
    guess3 = direct.solve._get_next_segment_guess(sol, sol.t[-1] + 1., x1)
    for arr1, arr2, arr3 in zip(guess1, guess2, guess3):
        np.testing.assert_array_equal(arr1, arr2)
        np.testing.assert_array_equal(arr2, arr3)


@pytest.mark.parametrize('u_bound', (None, .75))
@pytest.mark.parametrize('order', ('C', 'F'))
@pytest.mark.parametrize('n_nodes', (18, 19))
@pytest.mark.parametrize('n_nodes_init', (None, [8, 16]))
@pytest.mark.parametrize('time_map', ('rational', 'log', 'log2'))
@pytest.mark.parametrize('time_scale', (0.9, 1.0, 1.1))
def test_solve_infinite_horizon_lqr_antialias(u_bound, order, n_nodes,
                                              n_nodes_init, time_map,
                                              time_scale):
    """
    Basic test of an LQR-controlled linear system. The OCP is solved over an
    approximate infinite horizon and compared with LQR, which is known to be
    optimal. The solution is "antialiased" by combining multiple solutions
    together, each with a small number of nodes.
    """
    n_states = 3
    n_controls = 2

    t1 = 20.

    kwargs = {'n_nodes': n_nodes, 'n_nodes_init': n_nodes_init,
              'reshape_order': order, 'time_map': time_map,
              'time_scale': time_scale}

    atol = 0.05
    rtol = 0.05

    ocp, lqr = setup_lqr_test(n_states, n_controls, u_bound=u_bound, seed=_seed)
    x0 = ocp.sample_initial_conditions(n_samples=1, distance=1.)
    t, x, p, u = get_lqr_sol(ocp, lqr, x0, t1)

    start_time = time.time()

    ocp_sol = direct.solve.solve_infinite_horizon(ocp, t, x, u, **kwargs)

    comp_time = time.time() - start_time
    print(f'Solution time: {comp_time:1.2f} sec')

    assert ocp_sol.status == 0
    assert_matches_reference(ocp_sol, t, x, u, p=p if u_bound is None else None,
                             atol=atol, rtol=rtol)
