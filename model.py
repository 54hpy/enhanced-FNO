import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from Adam import Adam  # 自定义Adam优化器
from timeit import default_timer
from loss_HFNO import *  # 自定义工具函数
import matplotlib.pyplot as plt

class fft_3d(nn.Module):
    """
    3D傅里叶神经算子层 - 基础版本
    
    实现基于快速傅里叶变换的3D卷积操作，用于高效处理空间域到频域的转换。
    
    Attributes:
        modes1: x轴方向的傅里叶模式数
        modes2: y轴方向的傅里叶模式数
        modes3: z轴方向的傅里叶模式数
        inc: 输入通道数
        outc: 输出通道数
        weights1-4: 频域权重参数（四个象限）
    """
    
    def __init__(self, modes1, modes2, modes3, inc, outc):
        """
        初始化3D傅里叶层
        
        Args:
            modes1: x轴傅里叶模式数
            modes2: y轴傅里叶模式数
            modes3: z轴傅里叶模式数
            inc: 输入通道数
            outc: 输出通道数
        """
        super(fft_3d, self).__init__()
        
        self.modes1 = modes1  # 傅里叶模式数 x轴
        self.modes2 = modes2  # 傅里叶模式数 y轴
        self.modes3 = modes3  # 傅里叶模式数 z轴
        self.inc = inc       # 输入通道数维度
        self.outc = outc     # 输出通道数维度

        # 权重初始化缩放因子
        self.scale = 1 / (inc * outc)
        
        # 初始化四个象限的频域权重参数（复数类型）
        self.weights1 = nn.Parameter(self.scale * torch.rand(
            self.modes1, self.modes2, self.modes3, inc, outc, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(
            self.modes1, self.modes2, self.modes3, inc, outc, dtype=torch.cfloat))
        self.weights3 = nn.Parameter(self.scale * torch.rand(
            self.modes1, self.modes2, self.modes3, inc, outc, dtype=torch.cfloat))
        self.weights4 = nn.Parameter(self.scale * torch.rand(
            self.modes1, self.modes2, self.modes3, inc, outc, dtype=torch.cfloat))

    def compl_mul_3d(self, input, weights):
        """
        复数3D矩阵乘法
        
        Args:
            input: 输入张量 (batchsize, x, y, z, inc)
            weights: 权重张量 (x, y, z, inc, outc)
            
        Returns:
            输出张量 (batchsize, x, y, z, outc)
        """
        return torch.einsum("bxyzi,xyzio->bxyzo", input, weights)

    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量 (batchsize, N, N, N, n)
            
        Returns:
            x: 输出张量 (batchsize, N, N, N, outc)
        """
        batchsize = x.size(0)
        
        # 3D快速傅里叶变换（实数到复数）
        x_fft = torch.fft.rfftn(x, dim=[-4, -3, -2])  # x_fft = (batchsize, N, N, N/2+1, n)
        
        # 初始化输出频域张量
        out_fft = torch.zeros(batchsize, x.size(-4), x.size(-3), x.size(-2)//2 + 1, 
                             self.outc, dtype=torch.cfloat, device=x.device)

        # 四个象限的频域卷积操作
        # 第一象限: 低频区域
        out_fft[:, :self.modes1, :self.modes2, :self.modes3, :] = \
            self.compl_mul_3d(x_fft[:, :self.modes1, :self.modes2, :self.modes3, :], self.weights1)
        
        # 第二象限: x轴高频，y轴低频
        out_fft[:, -self.modes1:, :self.modes2, :self.modes3, :] = \
            self.compl_mul_3d(x_fft[:, -self.modes1:, :self.modes2, :self.modes3, :], self.weights2)
        
        # 第三象限: x轴低频，y轴高频
        out_fft[:, :self.modes1, -self.modes2:, :self.modes3, :] = \
            self.compl_mul_3d(x_fft[:, :self.modes1, -self.modes2:, :self.modes3, :], self.weights3)
        
        # 第四象限: 高频区域
        out_fft[:, -self.modes1:, -self.modes2:, :self.modes3, :] = \
            self.compl_mul_3d(x_fft[:, -self.modes1:, -self.modes2:, :self.modes3, :], self.weights4)

        # 逆傅里叶变换回到空间域
        x = torch.fft.irfftn(out_fft, dim=[-4, -3, -2], s=(x.size(-4), x.size(-3), x.size(-2)))
        return x


class fft_3d_high(nn.Module):
    """
    3D傅里叶神经算子层 - 高频增强版本
    
    专门处理高频信息的傅里叶层，用于捕捉更精细的空间特征。
    """
    
    def __init__(self, modes1_h, modes2_h, modes3_h, inc, outc):
        """
        初始化高频傅里叶层
        
        Args:
            modes1_h: x轴高频模式数
            modes2_h: y轴高频模式数
            modes3_h: z轴高频模式数
            inc: 输入通道数
            outc: 输出通道数
        """
        super(fft_3d_high, self).__init__()
        
        self.modes1_h = modes1_h  # 傅里叶模式数 x轴
        self.modes2_h = modes2_h  # 傅里叶模式数 y轴
        self.modes3_h = modes3_h  # 傅里叶模式数 z轴
        self.inc = inc           # 输入通道数维度
        self.outc = outc         # 输出通道数维度

        self.scale = 1 / (inc * outc)
        
        # 高频权重参数（覆盖更广的频域范围）
        self.weights = nn.Parameter(self.scale * torch.rand(
            2 * self.modes1_h, 2 * self.modes2_h, self.modes3_h, inc, outc, dtype=torch.cfloat))

    def compl_mul_3d(self, input, weights):
        """复数3D矩阵乘法（同基础版本）"""
        return torch.einsum("bxyzi,xyzio->bxyzo", input, weights)

    def forward(self, x):
        """
        高频傅里叶层前向传播
        
        Args:
            x: 输入张量 (batchsize, N, N, N, n)
            
        Returns:
            x: 输出张量 (batchsize, N, N, N, outc)
        """
        batchsize = x.size(0)
        
        # 傅里叶变换
        x_fft = torch.fft.rfftn(x, dim=[-4, -3, -2])
        
        # 初始化输出频域张量
        out_fft = torch.zeros(batchsize, x.size(-4), x.size(-3), x.size(-2)//2 + 1, 
                             self.outc, dtype=torch.cfloat, device=x.device)

        # 中心区域高频信息处理
        start_x = (x.size(-4) // 2 - self.modes1_h)
        start_y = (x.size(-3) // 2 - self.modes1_h)
        start_z = (x.size(-2) // 2 + 1 - 1 - self.modes2_h)
        
        out_fft[:, start_x:-start_x, start_y:-start_y, start_z:-1, :] = \
            self.compl_mul_3d(x_fft[:, start_x:-start_x, start_y:-start_y, start_z:-1, :], self.weights)

        # 逆傅里叶变换
        x = torch.fft.irfftn(out_fft, dim=[-4, -3, -2], s=(x.size(-4), x.size(-3), x.size(-2)))
        return x
    

class FNO_3d_high(nn.Module):
    """
    3D高频增强傅里叶神经算子模型
    
    结合基础傅里叶层和高频傅里叶层的混合架构，用于处理复杂的3D偏微分方程。
    """
    
    def __init__(self, modes1, modes2, modes3, modes1_h, modes2_h, modes3_h, width1, width2, width3, kernel_size):
        """
        初始化FNO-3D高频模型
        
        Args:
            modes1-3: 基础傅里叶模式数
            modes1_h-3_h: 高频傅里叶模式数
            width1-3: 各层宽度（特征维度）
            kernel_size: 卷积核大小
        """
        super(FNO_3d_high, self).__init__()

        # 模式参数设置
        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3
        self.modes1_h = modes1_h
        self.modes2_h = modes2_h
        self.modes3_h = modes3_h
        
        # 网络宽度设置
        self.width1 = width1
        self.width2 = width2
        self.width3 = width3

        # 卷积参数
        self.kernel_size = kernel_size
        self.stride = 1
        self.padding = ((self.width1 * self.stride - 1) + self.kernel_size - self.width1) // 2

        # 全连接层：输入坐标和特征映射
        self.fc1 = nn.Linear(4, self.width1)  # 3个空间坐标 + 1个特征
        self.fc2 = nn.Linear(self.width1, self.width2)
        self.fc3 = nn.Linear(self.width2, self.width3)

        # 基础傅里叶层序列
        self.conv1 = fft_3d(self.modes1, self.modes2, self.modes3, self.width1, self.width1)
        self.conv2 = fft_3d(self.modes1, self.modes2, self.modes3, self.width1, self.width1)
        self.conv3 = fft_3d(self.modes1, self.modes2, self.modes3, self.width1, self.width1)
        self.conv4 = fft_3d(self.modes1, self.modes2, self.modes3, self.width1, self.width1)

        # 高频傅里叶层
        self.conv_h1 = fft_3d_high(self.modes1_h, self.modes2_h, self.modes3_h, self.width1, self.width1)
        self.conv_h2 = fft_3d_high(self.modes1_h, self.modes2_h, self.modes3_h, self.width1, self.width1)

        # 空间卷积层（残差连接）
        self.w_h1 = nn.Conv3d(self.width1, self.width1, self.kernel_size, padding=self.padding)
        self.w_h2 = nn.Conv3d(self.width1, self.width1, self.kernel_size, padding=self.padding)

        self.w1 = nn.Conv3d(self.width1, self.width1, self.kernel_size, padding=self.padding)
        self.w2 = nn.Conv3d(self.width1, self.width1, self.kernel_size, padding=self.padding)
        self.w3 = nn.Conv3d(self.width1, self.width1, self.kernel_size, padding=self.padding)
        self.w4 = nn.Conv3d(self.width1, self.width1, self.kernel_size, padding=self.padding)

    def get_grid(self, shape, device):
        """
        生成3D坐标网格
        
        Args:
            shape: 输入张量形状 [batchsize, sizex, sizey, sizez, ...]
            device: 计算设备
            
        Returns:
            grid: 坐标网格张量 (batchsize, sizex, sizey, sizez, 3)
        """
        batchsize, sizex, sizey, sizez = shape[0], shape[1], shape[2], shape[3]
        
        # 生成均匀分布的坐标网格
        gridx = torch.tensor(np.linspace(0, 1, sizex), dtype=torch.float)
        gridx = gridx.reshape(1, sizex, 1, 1, 1).repeat([batchsize, 1, sizey, sizez, 1])
        
        gridy = torch.tensor(np.linspace(0, 1, sizey), dtype=torch.float)
        gridy = gridy.reshape(1, 1, sizey, 1, 1).repeat([batchsize, sizex, 1, sizez, 1])
        
        gridz = torch.tensor(np.linspace(0, 1, sizez), dtype=torch.float)
        gridz = gridz.reshape(1, 1, 1, sizez, 1).repeat([batchsize, sizex, sizey, 1, 1])
        
        return torch.cat((gridx, gridy, gridz), dim=-1).to(device)

    def forward(self, x):
        """
        模型前向传播
        
        Args:
            x: 输入张量 (batchsize, x, y, z, n)
            
        Returns:
            x: 输出预测结果 (batchsize, x, y, z, tn)
        """
        # 添加坐标信息
        grid = self.get_grid(x.shape, x.device)
        x = torch.cat((grid, x), dim=-1)
        
        # 初始特征映射
        x = self.fc1(x)
        x_h = x  # 保存副本用于高频路径

        # 高频路径处理
        x_h1 = self.conv_h1(x_h)
        x_h_temp = x.permute(0, 4, 1, 2, 3)
        x_h2 = self.w_h1(x_h_temp)
        x_h2 = x_h2.permute(0, 2, 3, 4, 1)
        x_h = x_h1 + x_h2  # 残差连接
        x_h = F.gelu(x_h)  # 激活函数

        x_h1 = self.conv_h2(x_h)
        x_h_temp = x.permute(0, 4, 1, 2, 3)
        x_h2 = self.w_h2(x_h_temp)
        x_h2 = x_h2.permute(0, 2, 3, 4, 1)
        x_h = x_h1 + x_h2
        x_h = F.gelu(x_h)

        # 基础路径处理（四层傅里叶卷积）
        x1 = self.conv1(x)
        x_temp = x.permute(0, 4, 1, 2, 3)
        x2 = self.w1(x_temp)
        x2 = x2.permute(0, 2, 3, 4, 1)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv2(x)
        x_temp = x.permute(0, 4, 1, 2, 3)
        x2 = self.w2(x_temp)
        x2 = x2.permute(0, 2, 3, 4, 1)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv3(x)
        x_temp = x.permute(0, 4, 1, 2, 3)
        x2 = self.w3(x_temp)
        x2 = x2.permute(0, 2, 3, 4, 1)
        x = x1 + x2
        x = F.gelu(x)

        x1 = self.conv4(x)
        x_temp = x.permute(0, 4, 1, 2, 3)
        x2 = self.w4(x_temp)
        x2 = x2.permute(0, 2, 3, 4, 1)
        x = x1 + x2

        # 合并基础路径和高频路径
        x = x + x_h

        # 输出层
        x = self.fc2(x)
        x = F.gelu(x)
        x = self.fc3(x)
        
        return x