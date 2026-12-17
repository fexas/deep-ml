import numpy as np

def ddpm_linear_schedule(beta_start: float, beta_end: float, T: int) -> dict:
    """
    Compute the DDPM linear noise schedule and derived quantities.

    Args:
        beta_start: Starting value of the beta (noise variance) schedule.
        beta_end: Ending value of the beta schedule.
        T: Number of diffusion timesteps.

    Returns:
        Dictionary with keys: 'betas', 'alphas', 'alpha_bars',
        'sqrt_alpha_bars', 'sqrt_one_minus_alpha_bars'.
    """
    if T == 1 and beta_start == beta_end:
        slope = 0 
    else:
        slope = (beta_end-beta_start)/(T-1)  
        
    betas = []
    alphas = []
    alpha_bars = []
    
    for i in range(T):
        beta = slope * i + beta_start
        alpha = 1 - beta
        betas.append(beta)
        alphas.append(alpha)
        alpha_bar = np.prod(alphas)
        alpha_bars.append(alpha_bar)
    
    sqrt_alpha_bars = [np.sqrt(alpha_bar) for alpha_bar in alpha_bars]
    sqrt_one_minus_alpha_bars = [np.sqrt(1-alpha_bar) for alpha_bar in alpha_bars]

    return{
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "sqrt_alpha_bars": sqrt_alpha_bars,
        "sqrt_one_minus_alpha_bars": sqrt_one_minus_alpha_bars
    }
        