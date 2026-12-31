import torch

class MyReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        # 1. 保存反向传播需要用到的输入张量
        ctx.save_for_backward(x)
        # 2. 计算前向结果：逐元素 max(0, x)
        return torch.clamp(x, min=0)

    @staticmethod
    def backward(ctx, grad_output):
        # 1. 取出前向保存的张量
        (x,) = ctx.saved_tensors

        # 2. 如果输入不需要梯度，直接返回 None
        if not ctx.needs_input_grad[0]:
            return None

        # 3. 链式法则：输入 > 0 的地方梯度原样传递，<= 0 的地方置 0
        grad_input = grad_output * (x > 0)
        return grad_input