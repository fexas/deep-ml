import numpy as np

def denoising_score_matching_loss(X: np.ndarray, noisy_X: np.ndarray, sigma: float, predicted_scores: np.ndarray) -> dict:
    """
    Compute the denoising score matching loss for score-based diffusion models.
    
    Args:
        X: Clean data points, shape (n_samples, d)
        noisy_X: Noisy data points, shape (n_samples, d)
        sigma: Noise standard deviation (positive scalar)
        predicted_scores: Model score predictions at noisy points, shape (n_samples, d)
    
    Returns:
        Dictionary with keys 'target_scores', 'loss', 'weighted_loss'
    """

    # 1. compute the target score noisy X = X + sigma * epsilon
    target_score = -1 * (noisy_X - X) / sigma**2 

    # 2. compute DSM loss
    csm_loss = np.mean(np.sum((predicted_scores - target_score)**2, axis=1))

    # 3. weighted loss (|| predicted_eps - eps ||**2 )
    weighted_loss = sigma**2 * csm_loss

    if target_score.shape[1] == 1 and target_score[0] == 1:
        target_score = target_score.item()
    else:
        target_score = target_score.tolist()

    csm_loss = csm_loss.item()
    weighted_loss = weighted_loss.item()

    return{
        'target_scores': target_score,
        'loss': csm_loss,
        'weighted_loss': weighted_loss
    }