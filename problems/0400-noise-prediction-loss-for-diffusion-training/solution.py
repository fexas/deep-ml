import numpy as np

def noise_prediction_loss(x_0, alpha_bar, t, epsilon, epsilon_pred):
    """
    Compute the noisy samples and noise prediction MSE loss for diffusion model training.
    
    Args:
        x_0: Clean data samples, shape (B, D)
        alpha_bar: Cumulative noise schedule, shape (T,)
        t: Timestep indices for each sample, shape (B,)
        epsilon: True Gaussian noise, shape (B, D)
        epsilon_pred: Predicted noise from model, shape (B, D)
    
    Returns:
        tuple: (x_t, loss) where x_t has shape (B, D) and loss is a scalar float
    """
    alpha_bar_t = alpha_bar[t] 
    one_minus_alpha_bar_t = 1 - alpha_bar_t
    alpha_bar_t = alpha_bar_t.reshape(-1,1) # (B,1)
    one_minus_alpha_bar_t = one_minus_alpha_bar_t.reshape(-1,1) # (B,1)
    
    x_t = np.sqrt(alpha_bar_t) * x_0 + np.sqrt(one_minus_alpha_bar_t) * epsilon
    
    mse_loss = np.mean(np.mean((epsilon_pred-epsilon)**2, axis=1))
    
    return x_t, mse_loss