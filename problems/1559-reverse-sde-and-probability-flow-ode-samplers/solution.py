import numpy as np


def reverse_sde_step(x, t, dt, beta_fn, score_fn, rng):
    """
    One Euler-Maruyama step of the VP reverse SDE (Song et al. 2021, eq. 6) from t to t - dt.
    The noise z is a single rng.standard_normal(x.shape) draw. Returns the new (N, d) array.
    """
    x_t_minus_dt = x + (beta_fn(t) * x / 2 + beta_fn(t)*score_fn(x,t)) * dt + np.sqrt(beta_fn(t) * dt)*rng.standard_normal(x.shape) # reverse sde 中 dt 也是反向的，实际为(-1 * dt)
    
    return x_t_minus_dt


def pf_ode_step(x, t, dt, beta_fn, score_fn):
    """
    One Euler step of the VP probability-flow ODE (eq. 13) from t to t - dt.
    Returns the new (N, d) array.
    """
    x_t_minus_dt = x + (beta_fn(t) * x / 2 + beta_fn(t)*score_fn(x,t)/2) * dt
    
    return x_t_minus_dt


def sample_vp(x_T, ts, beta_fn, score_fn, mode="ode", rng=None):
    """
    Run the chosen sampler over a decreasing time grid ts (step i: t = ts[i], dt = ts[i] - ts[i+1]).
    mode is "ode" or "sde" (rng required for "sde"). Returns the final (N, d) array.
    """
    if len(ts) == 0:
        raise ValueError("ValueError")
    
    x_t = x_T

    if mode=="ode":
        for t in range(len(ts)):
            if t != len(ts) - 1:
                dt = ts[t]-ts[t+1]
            else:
                dt = ts[t]    
            x_t = pf_ode_step(x_t, ts[t], dt, beta_fn, score_fn)
    elif mode=="sde":
        for t in range(len(ts)):
            if t != len(ts) - 1:
                dt = ts[t]-ts[t+1]
            else:
                dt = ts[t]
            x_t = reverse_sde_step(x_t, ts[t], dt, beta_fn, score_fn, rng)
    else:
        raise ValueError("ValueError")
    
    return x_t