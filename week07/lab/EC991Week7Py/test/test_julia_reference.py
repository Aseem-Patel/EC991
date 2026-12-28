"""The Python package gives the numbers of the Julia package (reference.txt)."""
import numpy as np
import pytest
from conftest import REF, julia_Z
from ec991week7 import *
from ec991week7 import ks_equilibrium


def same(name, x, **tol):
    np.testing.assert_allclose(np.ravel(x, order="F"), REF[name], **({"rtol": 1e-9, "atol": 1e-9} | tol), err_msg=name)


# ---------------------------------------------------------------- Part A: Krusell and Smith
def test_ks_setup():
    eco = KSEconomy()
    s = ks_setup(eco)
    same("ks_PZ", s.PZ)
    same("ks_Py", s.Py)
    same("ks_joint", joint_transition(eco))
    same("ks_N", s.N)
    same("ks_K_ra", s.K_ra)
    same("ks_Kgrid", s.Kgrid)
    same("ks_a", s.a)
    same("ks_a_dist", s.a_dist[::10])


def test_krusell_smith_algorithm(eq):
    same("ks_short_theta", eq.theta)
    same("ks_short_R2", eq.R2)
    same("ks_short_sigma", eq.sigma)
    same("ks_short_history", eq.history)
    same("ks_short_K", eq.K[::20])


def test_krusell_smith_default_economy(monkeypatch):
    # one pass of the algorithm at the default economy, from Julia's converged rule
    monkeypatch.setattr(ks_equilibrium, "simulate_Z", julia_Z)
    eq = solve_krusell_smith(KSEconomy(), theta_start=REF["ks_theta_start"].reshape((2, 2), order="F"))
    same("ks_theta", eq.theta)
    same("ks_R2", eq.R2)
    same("ks_sigma", eq.sigma)
    same("ks_history", eq.history)
    same("ks_K", eq.K[::20])
    same("ks_c", eq.sol.c[::7])
    same("ks_apol", eq.sol.apol[::7])
    same("ks_lambda", eq.lam[::10])
    same("ks_individual_rule", individual_rule(eq.sol, eq.s, 0, 1, 38.0))
    same("ks_forecast_errors", forecast_errors(eq)[:5])
    same("ks_business_cycle", business_cycle_stats(eq))
    same("ks_wealth", wealth_stats(eq))


# ---------------------------------------------------------------- Part B: sequence space
def same_transition(name, tr):
    for path in ("Z", "K", "Ks", "r", "w", "Y", "C", "gini", "gini_low", "gini_high", "constrained"):
        same(f"{name}_{path}", getattr(tr, path)[::4])
    same(f"{name}_history", tr.history)
    same(f"{name}_end_gap", tr.end_gap)


@pytest.mark.parametrize("name", ["ss", "ss_tax"])
def test_steady_states(name, request):
    x = request.getfixturevalue(name)
    same(name, [x.r, x.w, x.K, x.Ea])
    same(f"{name}_c", x.c[::7])
    same(f"{name}_apol", x.apol[::7])
    same(f"{name}_lambda", x.lam[::7])


def test_mit_shock_and_bkm(ss, tr):
    same_transition("mit", tr)
    # adding up impulse responses, with Julia's innovations
    same("bkm_K", bkm_simulate(impulse_response(tr.K, ss.K, 0.01), REF["bkm_eps"]))


def test_large_shock(ss):
    same_transition("mit_large", mit_shock(ss, eps=0.05, rho_Z=0.8))


def test_tax_reform(tr_tax):
    same_transition("tax", tr_tax)
