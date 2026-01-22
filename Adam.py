import math
import torch
from torch import Tensor
from typing import List, Optional
from torch.optim.optimizer import Optimizer

def adam(params: List[Tensor],
         grads: List[Tensor],
         exp_avgs: List[Tensor],
         exp_avg_sqs: List[Tensor],
         max_exp_avg_sqs: List[Tensor],
         state_steps: List[int],
         *,
         amsgrad: bool,
         beta1: float,
         beta2: float,
         lr: float,
         weight_decay: float,
         eps: float):
    r"""Functional API that performs Adam algorithm computation.
    See :class:`~torch.optim.Adam` for details.
    
    Functional API实现的Adam算法计算函数。
    
    Args:
        params: 需要优化的参数张量列表
        grads: 对应参数的梯度列表
        exp_avgs: 一阶矩估计的指数移动平均值
        exp_avg_sqs: 二阶矩估计的指数移动平均值
        max_exp_avg_sqs: 二阶矩估计的最大值（AMSGrad变体使用）
        state_steps: 每个参数的当前更新步数
        amsgrad: 是否使用AMSGrad变体
        beta1: 一阶矩估计的衰减率
        beta2: 二阶矩估计的衰减率
        lr: 学习率
        weight_decay: 权重衰减系数（L2正则化）
        eps: 数值稳定性的小常数
    """
    
    # 遍历所有参数进行更新
    for i, param in enumerate(params):
        # 获取当前参数的梯度、状态变量和步数
        grad = grads[i]
        exp_avg = exp_avgs[i]
        exp_avg_sq = exp_avg_sqs[i]
        step = state_steps[i]

        # 计算偏差校正系数
        bias_correction1 = 1 - beta1 ** step
        bias_correction2 = 1 - beta2 ** step

        # 应用权重衰减（L2正则化）
        if weight_decay != 0:
            grad = grad.add(param, alpha=weight_decay)

        # 更新一阶矩估计：指数移动平均
        exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
        # 更新二阶矩估计：指数移动平均
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad.conj(), value=1 - beta2)
        
        # 根据是否使用AMSGrad选择不同的分母计算方式
        if amsgrad:
            # 维护二阶矩估计的历史最大值
            torch.maximum(max_exp_avg_sqs[i], exp_avg_sq, out=max_exp_avg_sqs[i])
            # 使用历史最大值进行梯度归一化
            denom = (max_exp_avg_sqs[i].sqrt() / math.sqrt(bias_correction2)).add_(eps)
        else:
            # 标准Adam的分母计算
            denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

        # 计算实际步长（包含偏差校正）
        step_size = lr / bias_correction1

        # 更新参数：参数 = 参数 - 步长 * (一阶矩 / 分母)
        param.addcdiv_(exp_avg, denom, value=-step_size)


class Adam(Optimizer):
    r"""Implements Adam algorithm.
    
    实现Adam优化算法。
    
    该算法在《Adam: A Method for Stochastic Optimization》中提出。
    L2惩罚的实现遵循《Decoupled Weight Decay Regularization》中提出的修改。
    
    Args:
        params: 需要优化的参数迭代器或定义参数组的字典
        lr: 学习率（默认：1e-3）
        betas: 用于计算梯度及其平方的运行平均值的系数（默认：(0.9, 0.999)）
        eps: 添加到分母以提高数值稳定性的项（默认：1e-8）
        weight_decay: 权重衰减（L2惩罚）系数（默认：0）
        amsgrad: 是否使用论文《On the Convergence of Adam and Beyond》中的AMSGrad变体（默认：False）
        
    .. _Adam\: A Method for Stochastic Optimization:
        https://arxiv.org/abs/1412.6980
    .. _Decoupled Weight Decay Regularization:
        https://arxiv.org/abs/1711.05101
    .. _On the Convergence of Adam and Beyond:
        https://openreview.net/forum?id=ryQu7f-RZ
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, amsgrad=False):
        # 参数验证
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
        if not 0.0 <= weight_decay:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
            
        # 设置默认参数
        defaults = dict(lr=lr, betas=betas, eps=eps,
                        weight_decay=weight_decay, amsgrad=amsgrad)
        super(Adam, self).__init__(params, defaults)

    def __setstate__(self, state):
        r"""恢复优化器状态。
        
        主要用于向后兼容性处理。
        """
        super(Adam, self).__setstate__(state)
        # 确保每个参数组都有amsgrad默认值
        for group in self.param_groups:
            group.setdefault('amsgrad', False)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.
        
        执行单次优化步骤。
        
        Args:
            closure: 一个重新评估模型并返回损失的可调用函数（可选）
            
        Returns:
            计算得到的损失值（如果提供了closure）
        """
        loss = None
        # 如果提供了closure，执行并获取损失
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # 遍历所有参数组
        for group in self.param_groups:
            # 初始化临时列表存储当前参数组的状态
            params_with_grad = []  # 有梯度的参数
            grads = []             # 参数对应的梯度
            exp_avgs = []          # 一阶矩估计
            exp_avg_sqs = []       # 二阶矩估计
            max_exp_avg_sqs = []   # 二阶矩估计的最大值（AMSGrad）
            state_steps = []       # 参数更新步数
            beta1, beta2 = group['betas']

            # 遍历当前参数组中的所有参数
            for p in group['params']:
                if p.grad is not None:
                    params_with_grad.append(p)
                    # 检查梯度是否稀疏（Adam不支持稀疏梯度）
                    if p.grad.is_sparse:
                        raise RuntimeError('Adam does not support sparse gradients, please consider SparseAdam instead')
                    grads.append(p.grad)

                    # 获取参数的优化器状态
                    state = self.state[p]
                    # 延迟状态初始化：第一次见到该参数时设置初始状态
                    if len(state) == 0:
                        state['step'] = 0
                        # 梯度值的指数移动平均
                        state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        # 平方梯度值的指数移动平均
                        state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        if group['amsgrad']:
                            # 维护平方梯度值的指数移动平均的最大值
                            state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    # 将状态变量添加到列表
                    exp_avgs.append(state['exp_avg'])
                    exp_avg_sqs.append(state['exp_avg_sq'])

                    if group['amsgrad']:
                        max_exp_avg_sqs.append(state['max_exp_avg_sq'])

                    # 更新参数步数
                    state['step'] += 1
                    # 记录更新后的步数
                    state_steps.append(state['step'])

            # 调用functional API执行实际的Adam更新
            adam(params_with_grad,
                 grads,
                 exp_avgs,
                 exp_avg_sqs,
                 max_exp_avg_sqs,
                 state_steps,
                 amsgrad=group['amsgrad'],
                 beta1=beta1,
                 beta2=beta2,
                 lr=group['lr'],
                 weight_decay=group['weight_decay'],
                 eps=group['eps'])
        return loss