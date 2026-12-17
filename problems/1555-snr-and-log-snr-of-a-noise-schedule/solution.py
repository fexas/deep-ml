import numpy as np


def snr_analysis(betas=None, alpha_bars=None, decimals=4):
    """
    SNR view of a discrete noise schedule indexed by t = 1..T.

    betas:      optional 1-D array of per-step variances beta_t (alpha_bar by cumulative product)
    alpha_bars: optional 1-D array of alpha_bar_t (used directly when given)

    Returns a dict with keys "alpha_bar", "snr", "log_snr" (lists rounded to `decimals`)
    and "first_t_snr_below_1" (1-indexed int, -1 if SNR never drops below 1).
    """
    
    if alpha_bars == None:
        alphas = [1 - beta for beta in betas]
        alpha_bars = []
        for i in range(len(alphas)):
            alpha_bar = np.prod(alphas[:i+1])
            alpha_bars.append(alpha_bar)
        alpha_bars = np.array(alpha_bars)
    else:
        alpha_bars = np.array(alpha_bars)
    
    snr = alpha_bars / (1-alpha_bars)
    log_snr = np.log(snr)
    
    first_t_snr_below_1=-1
    for i, sn in enumerate(snr):
        if sn < 1:
            first_t_snr_below_1 = i+1
            break
    
    return{
        "alpha_bar": [round(alpha_bar,decimals) for alpha_bar in alpha_bars],
        "snr": [round(sn, decimals) for sn in snr],
        "log_snr": [round(log_sn, decimals) for log_sn in log_snr],
        "first_t_snr_below_1":first_t_snr_below_1
    }


def compare_linear_cosine(T, fractions, decimals=4):
    """
    Compare the Ho et al. linear schedule (betas from 1e-4 to 0.02) with the
    Nichol & Dhariwal cosine schedule (s = 0.008) at timesteps t = max(1, round(r * T)).

    Returns a dict with keys "t", "linear_alpha_bar", "cosine_alpha_bar",
    "linear_log_snr", "cosine_log_snr".
    """
    
    beta_start = 1e-4
    beta_end = 0.02
    s = 0.008
    if T > 1:
        slope = (beta_end-beta_start)/(T-1)
    else:
        slope = 0
    linear_beta_schedule = [slope * i + beta_start for i in range(T)]
    
    alpha_raw_schedule = [np.cos((t/T+s)*np.pi/((1+s)*2))**2 for t in range(T+1)]
    cosine_beta_schedule = []
    for t in range(T):
        cosine_beta_schedule.append(1-alpha_raw_schedule[t+1]/alpha_raw_schedule[t])
    
    t = [np.max([1,round(fraction*T)]) for fraction in fractions]
    t_index = [tt - 1 for tt in t]
    linear_dict = snr_analysis(betas=linear_beta_schedule,decimals=decimals)
    cosine_dict = snr_analysis(betas=cosine_beta_schedule,decimals=decimals)
    
    linear_alpha_bar = [linear_dict["alpha_bar"][tt_index] for tt_index in t_index]
    linear_log_snr = [linear_dict["log_snr"][tt_index] for tt_index in t_index]
    cosine_alpha_bar = [cosine_dict["alpha_bar"][tt_index] for tt_index in t_index]
    cosine_log_snr = [cosine_dict["log_snr"][tt_index] for tt_index in t_index]

    return{
        "t":t,
        "linear_alpha_bar": linear_alpha_bar,
        "cosine_alpha_bar": cosine_alpha_bar,
        "linear_log_snr": linear_log_snr,
        "cosine_log_snr": cosine_log_snr
    }

