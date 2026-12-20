import numpy as np

def classifier_free_guidance_step(
    eps_uncond: list,
    eps_cond: list,
    x_t: list,
    guidance_scale: float,
    alpha_bar_t: float,
    alpha_bar_t_minus_1: float,
    beta_t: float
) -> tuple:
    """
    Perform one reverse diffusion step with Classifier-Free Guidance.
    
    Args:
        eps_uncond: Unconditional noise prediction from the model
        eps_cond: Conditional noise prediction from the model
        x_t: Current noisy sample at timestep t
        guidance_scale: CFG weight (w). w=1 gives standard conditional, w>1 amplifies conditioning
        alpha_bar_t: Cumulative product of alpha up to timestep t
        alpha_bar_t_minus_1: Cumulative product of alpha up to timestep t-1
        beta_t: Noise schedule value at timestep t
    
    Returns:
        Tuple of (guided_eps, predicted_x0, posterior_mean) as lists rounded t
        
    """
    xt = np.asarray(x_t)
    eps_uncond = np.asarray(eps_uncond)
    eps_cond = np.asarray(eps_cond)
    
    
    # 1. Compute the guided noise prediction by combining unconditional and conditional predictions using the guidance scale
    eps_guide = guidance_scale * (eps_cond - eps_uncond) + eps_uncond
    
    # 2. Estimate the clean sample (x_0) from the guided noise prediction and the current noisy sample

    x0_pred = (xt - np.sqrt(1-alpha_bar_t)*eps_guide) / np.sqrt(alpha_bar_t)
    
    # 3. Compute the posterior mean for the previous timestep using the estimated clean sample (DDIM Deterministic Sampling)
    # xt_minus_1_pred = np.sqrt(alpha_bar_t_minus_1) * x0_pred + np.sqrt(1-alpha_bar_t_minus_1)*eps_guide
    beta_t = 1 - alpha_bar_t/alpha_bar_t_minus_1
    alpha_t = 1 - beta_t
    xt_minus_1_pred = (x_t - beta_t * eps_guide / np.sqrt(1-alpha_bar_t)) / np.sqrt(alpha_t)
    
    eps_guide = np.round(eps_guide, 4)
    x0_pred = np.round(x0_pred, 4)
    xt_minus_1_pred = np.round(xt_minus_1_pred, 4)
    if eps_guide.shape[0] == 1:
        eps_guide = [eps_guide.item()]
        x0_pred = [x0_pred.item()]
        xt_minus_1_pred = [xt_minus_1_pred.item()]
    else:
        eps_guide = eps_guide.tolist()
        x0_pred = x0_pred.tolist()
        xt_minus_1_pred = xt_minus_1_pred.tolist()
    
    return eps_guide, x0_pred, xt_minus_1_pred