import torch

def linear_backward(grad_output, x, W):
    # TODO: return (grad_input, grad_W, grad_b) for y = x @ W.T + b
    
    # chain rule
    # Vector-Jacobian Product (VJP)
    grad_output = torch.tensor(grad_output, dtype=torch.float32)
    x = torch.tensor(x, dtype = torch.float32)
    W = torch.tensor(W, dtype=torch.float32)
    grad_input = grad_output @ W
    grad_W = grad_output.T @ x
    grad_b = grad_output.sum(axis=0)

    return grad_input, grad_W, grad_b
    

