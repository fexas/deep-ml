import numpy as np

def diffusion_loss(x_0: np.ndarray, t: int, beta_start: float, beta_end: float, num_timesteps: int, noise: np.ndarray, predicted_noise: np.ndarray) -> float:
    """
    Compute the reconstruction loss for diffusion model training.
    
    Args:
        x_0: Original input data (numpy array)
        t: Timestep (1-indexed, from 1 to num_timesteps)
        beta_start: Starting value of linear beta schedule
        beta_end: Ending value of linear beta schedule
        num_timesteps: Total number of diffusion timesteps
        noise: True noise array (same shape as x_0)
        predicted_noise: Model's predicted noise (same shape as x_0)
    
    Returns:
        Mean squared error loss (float)
    """
    
    beta_linear_schedule = []
    for i in range(num_timesteps):
        beta_linear_schedule.append((beta_end-beta_start)*i/(num_timesteps-1) + beta_start)
    alpha_linear_schedule = [1- beta_t for beta_t in beta_linear_schedule]
    
    alpha_bar_schedule = []
    for i in range(num_timesteps):
        alpha_bar_i = 1
        for j in range(i+1):
            alpha_bar_i *= alpha_linear_schedule[j]
        alpha_bar_schedule.append(alpha_bar_i)
    
    x_t = np.sqrt(alpha_bar_schedule[t-1])*x_0 + np.sqrt(1-alpha_bar_schedule[t-1])*noise
    predicted_x_0 = (x_t - np.sqrt(1-alpha_bar_schedule[t-1])*predicted_noise) / np.sqrt(alpha_bar_schedule[t-1])
    
    return np.mean((predicted_x_0 - x_0)**2)