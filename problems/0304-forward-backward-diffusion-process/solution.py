import numpy as np

def diffusion_process(x_0: np.ndarray, 
                      betas: np.ndarray,
                      timestep: int,
                      forward_noise: np.ndarray,
                      predicted_noise: np.ndarray,
                      backward_noise: np.ndarray = None) -> tuple:
    """
    Implement forward and backward diffusion processes.
    
    Args:
        x_0: Original clean data (any shape)
        betas: Noise schedule array of shape (T,)
        timestep: Current timestep t (1-indexed)
        forward_noise: Noise epsilon for forward diffusion
        predicted_noise: Model's predicted noise for backward diffusion
        backward_noise: Random noise z for stochastic backward step
    
    Returns:
        tuple: (x_t, x_t_minus_1) - noisy and denoised samples
    """
    alphas = [1-beta for beta in betas]
    alpha_bars = []
    T = len(betas)
    for i in range(T):
        alpha_bar_i = 1
        for j in range(i+1):
            alpha_bar_i *= alphas[j]
        alpha_bars.append(alpha_bar_i)
        
    
    x_t = np.sqrt(alpha_bars[timestep-1]) * x_0 + np.sqrt(1-alpha_bars[timestep-1]) * forward_noise
    predicted_x0 = (x_t - np.sqrt(1-alpha_bars[timestep-1])*predicted_noise)/np.sqrt(alpha_bars[timestep-1])
    if timestep == 1:
        predicted_x_t_minus_1 = predicted_x0
    elif timestep <= T:
        sigma_t = np.sqrt((1-alpha_bars[timestep-2]) * betas[timestep-1] /(1-alpha_bars[timestep-1]))
        predicted_x_t_minus_1 = np.sqrt(alpha_bars[timestep-2]) * predicted_x0 + np.sqrt(1-alpha_bars[timestep-2]-sigma_t**2) * predicted_noise + sigma_t * backward_noise
    else:
        raise ValueError('invalid timestep')
    
    return x_t, predicted_x_t_minus_1