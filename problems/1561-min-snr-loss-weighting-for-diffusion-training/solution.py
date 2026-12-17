import numpy as np

def snr(alpha_bar):
    """
    Signal-to-noise ratio alpha_bar / (1 - alpha_bar), element-wise.
    """
    snr = [a_bar / (1-a_bar) for a_bar in alpha_bar]
    
    return snr


def min_snr_weights(alpha_bar, gamma, prediction="eps"):
    """
    Min-SNR-gamma weight for each alpha_bar, as a weight on the network's own loss.

    prediction: "x0"  -> min(SNR, gamma)
                "eps" -> min(SNR, gamma) / SNR
                "v"   -> min(SNR, gamma) / (SNR + 1)
    Raise ValueError for any other prediction string.
    """
    snr_ = snr(alpha_bar)
    
    if prediction == "x0":
        weight_t = [np.min([sn_, gamma]) for sn_ in snr_]
    elif prediction == "eps":
        weight_t = [np.min([sn_,gamma])/ sn_ for sn_ in snr_]
    elif prediction == "v":
        weight_t = [np.min([sn_,gamma])/ (sn_+1) for sn_ in snr_]
    else:
        raise ValueError("invalid prediction value!")
    
    return weight_t

def min_snr_loss(pred, target, alpha_bar_t, gamma, prediction="eps"):
    """
    pred, target: (n, ...) arrays; alpha_bar_t: (n,) alpha_bar of each sample's timestep.

    Returns a dict:
      "weights":       list of n weights rounded to 6 decimals
      "per_sample":    list of n unweighted MSEs (mean over non-batch dims) rounded to 6 decimals
      "weighted_loss": float, mean over the batch of weight * per-sample loss, rounded to 6 decimals
      "uniform_loss":  float, plain mean of the per-sample losses, rounded to 6 decimals
    """
    n = pred.shape[0]
    weights = min_snr_weights(alpha_bar_t, gamma, prediction)
    weights = np.array(weights)
    diff = (pred-target).reshape(n,-1)
    sq_diff = np.mean(diff**2,axis=-1)
    weighted_loss = np.mean(weights*sq_diff)
    uniform_loss = np.mean(sq_diff)
    per_sample = sq_diff.tolist()
    per_sample = [round(per_sample_mse,6) for per_sample_mse in per_sample]
    
    return{
        "weights": weights,
        "per_sample": per_sample,
        "weighted_loss": round(float(weighted_loss),6),
        "uniform_loss": round(float(uniform_loss),6)
    }
