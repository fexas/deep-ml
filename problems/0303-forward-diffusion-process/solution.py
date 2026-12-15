import numpy as np

def forward_diffusion(x_0: np.ndarray, t: int, beta_start: float, beta_end: float, num_timesteps: int, noise: np.ndarray) -> np.ndarray:
    """
    Apply forward diffusion process to add noise to input data.
    
    Args:
        x_0: Original input data (numpy array)
        t: Timestep (1-indexed, from 1 to num_timesteps)
        beta_start: Starting value of linear beta schedule
        beta_end: Ending value of linear beta schedule
        num_timesteps: Total number of diffusion timesteps
        noise: Noise array (same shape as x_0)
    
    Returns:
        Noisy sample x_t as numpy array
    """
    beta_linear_schedule = [(beta_end-beta_start)*i/(num_timesteps-1) + beta_start for i in range(num_timesteps)]
    alpha_schedule = [1-beta for beta in beta_linear_schedule]
    alpha_bar_schedule = []
    for i in range(num_timesteps):
        alpha_bar_i = 1
        for j in range(i+1):
            alpha_bar_i *= alpha_schedule[j]
        alpha_bar_schedule.append(alpha_bar_i)
    
    x_t = np.sqrt(alpha_bar_schedule[t-1])*x_0 + np.sqrt(1-alpha_bar_schedule[t-1])*noise
    return x_t