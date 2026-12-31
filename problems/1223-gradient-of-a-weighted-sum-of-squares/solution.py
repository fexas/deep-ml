import torch

def grad_wss(w_list, x_list):
    """Build w (requires_grad) and x from lists, compute
    loss = 0.5 * sum((w * x)**2), backward, return w.grad
    as a list of floats rounded to 4 decimals.
    """
    w = torch.tensor(w_list, dtype=torch.float32, requires_grad=True)
    x = torch.tensor(x_list, dtype=torch.float32)
    
    loss = 0.5 * sum((w * x)**2)
    loss.backward()

    if torch.numel(w) == 1:
        w_grad = w.grad.item()
        w_grad = round(w_grad,4)
    else:
        w_grad = w.grad.tolist()
        w_grad = [round(wg, 4) for wg in w_grad]
    return w_grad
