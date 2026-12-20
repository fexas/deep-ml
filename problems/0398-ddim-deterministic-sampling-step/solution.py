import numpy as np

def ddim_sample_step(x_t: np.ndarray, noise_pred: np.ndarray, alpha_bar_t: float, alpha_bar_t_prev: float) -> tuple:
    """
    Perform one deterministic DDIM sampling step.
    
    Args:
        x_t: Noisy sample at timestep t, shape (D,)
        noise_pred: Predicted noise from the model, shape (D,)
        alpha_bar_t: Cumulative alpha at timestep t
        alpha_bar_t_prev: Cumulative alpha at timestep t-1
    
    Returns:
        Tuple of (pred_x0, x_t_prev), each a numpy array rounded to 4 decimals
    """
    
    beta_t = alpha_bar_t / alpha_bar_t_prev
    sigma_t = np.sqrt((1-alpha_bar_t_prev)* beta_t /(1-alpha_bar_t)) 
    
    pred_x0 = (x_t - np.sqrt(1 - alpha_bar_t)*noise_pred) / np.sqrt(alpha_bar_t)
    x_t_prev = np.sqrt(alpha_bar_t_prev) * pred_x0 + np.sqrt(1-alpha_bar_t_prev) * noise_pred
    
    
    pred_x0 = np.round(pred_x0, 4)
    x_t_prev = np.round(x_t_prev,4)
    
    if pred_x0.shape[0] == 1:
        pred_x0 = pred_x0
        x_t_prev = x_t_prev
    else:
        print("shape:",pred_x0.shape[0])
        pred_x0 = pred_x0
        x_t_prev = x_t_prev
        
    return pred_x0, x_t_prev