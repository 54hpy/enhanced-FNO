import torch
import numpy as np
import torch.nn as nn
import operator
from functools import reduce
from functools import partial

#################################################
#
# Utilities - 工具函数模块
#
#################################################

# 自动检测并设置计算设备（GPU或CPU）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Lp_loss(object):
    """
    Lp范数损失函数
    
    计算预测值和真实值之间的Lp范数距离,持绝对误差和相对误差计算。
    """
    
    def __init__(self, dim=None, p=None, size_average=True, reduction=True):
        """
        初始化Lp损失函数
        
        Args:
            dim: 数据维度（用于网格缩放）
            p: 范数阶数
            size_average: 是否对批次求平均
            reduction: 是否进行归约操作
            
        Raises:
            AssertionError: 当维度或范数阶数非正时抛出异常
        """
        super(Lp_loss, self).__init__()

        # 参数验证
        assert dim > 0 and p > 0

        self.dim = dim
        self.p = p
        self.reduction = reduction
        self.size_average = size_average

    def abs(self, x, y):
        """
        计算绝对Lp损失
        
        Args:
            x: 预测值张量
            y: 真实值张量
            
        Returns:
            loss: 绝对Lp损失值
        """
        num_examples = x.size()[0]

        # 基于均匀网格的尺度调整
        h = 1.0 / (x.size()[1] - 1.0)
        all_norms = (h ** (self.dim / self.p)) * torch.norm(
            x.reshape(num_examples, -1) - y.reshape(num_examples, -1), self.p, 1)

        if self.reduction:
            if self.size_average:
                return torch.mean(all_norms)
            else:
                return torch.sum(all_norms)

        return all_norms

    def rel(self, x, y):
        """
        计算相对Lp损失
        
        Args:
            x: 预测值张量
            y: 真实值张量
            
        Returns:
            loss: 相对Lp损失值(测误差与真实值范数的比值)
        """
        num_examples = x.size()[0]

        diff_norms = torch.norm(x.reshape(num_examples, -1) - y.reshape(num_examples, -1), self.p, 1)
        y_norms = torch.norm(y.reshape(num_examples, -1), self.p, 1)

        if self.reduction:
            if self.size_average:
                return torch.mean(diff_norms / y_norms)
            else:
                return torch.sum(diff_norms / y_norms)

        return diff_norms / y_norms

    def __call__(self, x, y, mode):
        """
        调用损失函数
        
        Args:
            x: 预测值张量
            y: 真实值张量
            mode: 损失模式('abs'或'rel')
            
        Returns:
            loss: 计算得到的损失值
            
        Raises:
            ValueError: 当模式参数无效时抛出异常
        """
        if mode == 'rel':
            return self.rel(x, y)
        elif mode == 'abs':
            return self.abs(x, y)
        else:
            raise ValueError("Invalid mode. Choose 'abs' or 'rel'.")


class Lp_causality(object): #引入损失项的损失函数
    def __init__(self,dim,p):
        super(Lp_causality,self).__init__()

        assert dim>0 and p>0

        self.dim = dim
        self.p = p
        self.delta = 0.99
        self.eta = 1e-4

    def w(self,diff):
        t = diff.size()[0]
        epsilon = 1e-2*torch.ones(t).cuda()
        omiga = torch.ones(t).cuda()
        """ lembda = 1e3
        diff[0] = lembda*diff[0] """
        for tt in range(1,t):
            omiga[tt] = torch.exp(-1*epsilon[tt]*torch.sum(diff[0:tt-1]))
            if omiga[tt] > self.delta:
                omiga[tt] = 1

        #diff = omiga*diff
        #diff = torch.mean(diff,dim=0)
        return omiga

    def loss(self,x,y):
        t = x.size()[-1]
        num = x.size()[0]
        x = x.reshape(num,-1,t)
        y = y.reshape(num,-1,t)
        yy = torch.norm(y,p=self.p,dim=-2)
        dif_yy = torch.norm(yy,dim=0)
        diff_t = torch.norm(x-y,p=self.p,dim=-2)
        diff = torch.mean(diff_t,dim=0)
        return diff,dif_yy
    def diff_w(self,x,y):
        diff_t,_ = self.loss(x,y)
        omiga = self.w(diff_t)
        diff_omiga = omiga*diff_t
        diff = torch.mean(diff_omiga)
        return diff

    def diff_0(self,x,y):
        diff_t,diff_tt = self.loss(x,y)
        diff1 = torch.mean(diff_t)
        diff2 = torch.mean(diff_tt)
        return diff1/diff2
    
    def diff_wrel(self,x,y):
        diff_t,dif_yy = self.loss(x,y)
        t = diff_t.size()[0]
        omiga = self.w(diff_t)
        for tt in range(t):
            if(dif_yy[tt]) == 0:
                dif_yy[tt] = self.eta
        diff_t = diff_t/dif_yy        
        diff_omiga = omiga*diff_t
        diff = torch.mean(diff_omiga)
        return diff


def count_params(model):
    """
    计算模型的参数数量
    
    Args:
        model: PyTorch模型
        
    Returns:
        param_count: 模型参数总数
    """
    c = 0
    for p in list(model.parameters()):
        # 处理复数参数和实数参数
        c += reduce(operator.mul, 
                    list(p.size() + (2,) if p.is_complex() else p.size()))
    return c