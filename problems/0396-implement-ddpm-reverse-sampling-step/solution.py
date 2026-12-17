import numpy as np

def ddpm_reverse_step(x_t: np.ndarray, predicted_noise: np.ndarray, t: int,
                     betas: np.ndarray, noise: np.ndarray = None) -> np.ndarray:
    """
    Perform a single reverse (denoising) step of the DDPM sampling process.
    
    Args:
        x_t: Noisy sample at timestep t, shape (D,)
        predicted_noise: Model's noise prediction, shape (D,)
        t: Current timestep (1-indexed)
        betas: Noise schedule array, shape (T,)
        noise: Optional noise array for stochastic component, shape (D,)
    
    Returns:
        Denoised sample x_{t-1}, shape (D,)
    """
    alphas = 1 - betas
    posterior_mean = (x_t - betas[t-1]/np.sqrt(1-np.prod(alphas[:t])) * predicted_noise) / np.sqrt(alphas[t-1])
    
    sigma_t = np.sqrt(betas[t-1]) 
    if t == 1:
        predicted_x_t_minus_one = posterior_mean 
    else:
        predicted_x_t_minus_one = posterior_mean + sigma_t * noise
    
    return predicted_x_t_minus_one