from scipy.integrate import solve_ivp

def propagate_orbit(ode_func, y0, t_span, t_eval, args=(), rtol=1e-10, atol=1e-12, method="DOP853"):
    """Propagate orbit using the specified ODE function and initial conditions."""
    sol = solve_ivp(ode_func, t_span, y0, t_eval=t_eval, args=args, rtol=rtol, atol=atol, method=method)
    if not sol.success: raise RuntimeError(sol.message)
    return sol.t, sol.y
