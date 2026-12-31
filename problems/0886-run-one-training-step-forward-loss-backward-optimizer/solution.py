import torch
import torch.nn as nn
import torch.nn.functional as F

def train_one_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
    # TODO: build an SGD optimizer, run one full forward/loss/backward/step cycle,
    # and return the pre-update loss as a Python float.
    
    optimizer = torch.optim.SGD(model.parameters(), lr)

    optimizer.zero_grad() # 1. 清空梯度
    y_pred = model(x) # 2. 前向传播
    n = y_pred.shape[0]
    mse_loss = torch.sum((y_pred-y)**2) / n # 3. 计算loss
    mse_loss.backward() #反向传播
    optimizer.step()

    return mse_loss.item()
