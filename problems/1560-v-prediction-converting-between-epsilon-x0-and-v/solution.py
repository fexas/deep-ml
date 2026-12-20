import numpy as np


def to_v(x0, eps, alpha_bar):
    """
    v = alpha_t * eps - sigma_t * x0 with alpha_t = sqrt(alpha_bar), sigma_t = sqrt(1 - alpha_bar).
    alpha_bar is a scalar or an (N,) array broadcast along the batch axis of (N, ...) arrays.
    """
    alpha_t = np.sqrt(alpha_bar)
    sigma_t = np.sqrt(1-alpha_bar)
    
    def vec_reshape(vec, d):
        return  vec.reshape([vec.shape[0]]+ [1] * d)
    
    
    if isinstance(alpha_bar, np.ndarray):
        alpha_t = vec_reshape(alpha_t, x0.ndim-1)
        sigma_t = vec_reshape(sigma_t, x0.ndim-1)
    
    v = alpha_t * eps - sigma_t * x0
    
    return v
    


def v_to_eps(v, x_t, alpha_bar):
    """
    eps = sigma_t * x_t + alpha_t * v.
    """
    alpha_t = np.sqrt(alpha_bar)
    sigma_t = np.sqrt(1-alpha_bar)
    
    def vec_reshape(vec, d):
        return  vec.reshape([vec.shape[0]]+ [1] * d)
    
    if isinstance(alpha_bar, np.ndarray):
        alpha_t = vec_reshape(alpha_t, x_t.ndim-1)
        sigma_t = vec_reshape(sigma_t, x_t.ndim-1)
    
    eps = sigma_t * x_t + alpha_t * v
    
    return eps


def v_to_x0(v, x_t, alpha_bar):
    """
    x0 = alpha_t * x_t - sigma_t * v.
    """
    alpha_t = np.sqrt(alpha_bar)
    sigma_t = np.sqrt(1-alpha_bar)
    
    def vec_reshape(vec, d):
        return  vec.reshape([vec.shape[0]]+ [1] * d)
    
    if isinstance(alpha_bar, np.ndarray):
        alpha_t = vec_reshape(alpha_t, x_t.ndim-1)
        sigma_t = vec_reshape(sigma_t, x_t.ndim-1)
    
    x0 = alpha_t * x_t - sigma_t * v
    
    return x0


def prediction_losses(x0, eps, alpha_bar, v_pred, decimals=6):
    """
    Build x_t and the true v, convert v_pred to eps_hat and x0_hat, and return a dict with keys
    "v_loss", "eps_loss", "x0_loss": mean squared errors over all elements, rounded to `decimals`.
    """
    
    alpha_t = np.sqrt(alpha_bar)
    sigma_t = np.sqrt(1-alpha_bar)
    
    def vec_reshape(vec, d):
        return  vec.reshape([vec.shape[0]]+ [1] * d)
    
    if isinstance(alpha_bar, np.ndarray):
        alpha_t = vec_reshape(alpha_t, x0.ndim-1)
        sigma_t = vec_reshape(sigma_t, x0.ndim-1)
    
    x_t = alpha_t * x0 + sigma_t * eps
    eps_hat = v_to_eps(v_pred, x_t, alpha_bar)
    x0_hat = v_to_x0(v_pred, x_t, alpha_bar)
    
    eps_loss = np.round( np.mean((eps_hat-eps)**2), decimals)
    x0_loss = np.round( np.mean((x0_hat-x0)**2), decimals )
    v_loss = np.round( eps_loss + x0_loss, decimals )
    
    return{
        "v_loss": v_loss.item(),
        "eps_loss": eps_loss.item(),
        "x0_loss": x0_loss.item()
    }