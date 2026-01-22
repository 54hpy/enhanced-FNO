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

class dataload(object):
    """
    3D全波形反演(FWI)数据加载器
    
    用于加载和处理3D速度场数据和对应的波形数据，支持随机和顺序数据加载。
    
    Attributes:
        batchsize: 批次大小
        n: 数据总量
        path_v_data: 速度场数据文件路径模板
        path_u_data: 波形数据文件路径模板
        type: 数据文件扩展名
    """
    
    def __init__(self, batchsize, n):
        """
        初始化3D数据加载器
        
        Args:
            batchsize: 每个批次的样本数量
            n: 数据集中总样本数量
        """
        super(dataload, self).__init__()
        self.batchsize = batchsize
        self.n = n
        
        # 数据文件路径配置
        self.path_v_data = r"/data/houpy/FWI_100_200_straight_line_noball/v_data/v_data_"
        self.path_u_data = r"/data/houpy/FWI_100_200_straight_line_noball/u_data/u_data_"
        self.type = ".npy"
    
    def rand(self):
        """
        生成随机分组的批次索引
        
        Returns:
            groups: 批次索引列表，每个元素包含一个批次的索引
            
        Raises:
            ValueError: 当数据总量不能被批次大小整除时抛出异常
        """
        if self.n % self.batchsize != 0:
            raise ValueError("Total number of data must be divisible by batchsize")
        
        # 生成随机排列的索引并分组
        indic = torch.randperm(self.n)
        groups = [indic[i * self.batchsize:(i + 1) * self.batchsize] 
                 for i in range(self.n // self.batchsize)]
        return groups
    
    def order(self, nn):
        """
        生成顺序分组的批次索引
        
        Args:
            nn: 起始索引
            
        Returns:
            ord: 顺序批次索引列表
            
        Raises:
            ValueError: 当数据总量不能被批次大小整除时抛出异常
        """
        if self.n % self.batchsize != 0:
            raise ValueError("Total number of data must be divisible by batchsize")
        
        # 生成连续索引并分组
        indic = torch.arange(nn, nn + self.n)
        ord = [indic[i * self.batchsize:(i + 1) * self.batchsize] 
              for i in range(self.n // self.batchsize)]
        return ord
    
    def data(self, group):
        """
        加载指定索引组的数据
        
        Args:
            group: 包含数据索引的张量或列表
            
        Returns:
            x: 速度场数据，形状为[batchsize, spatial_dims..., 1]
            y: 波形数据，形状为[batchsize, spatial_dims..., temporal_dim]
        """
        a, b = [], []  # 分别存储速度场和波形数据
        
        # 逐个加载每个索引对应的数据
        for j in range(self.batchsize):
            # 加载速度场数据
            v = np.load(self.path_v_data + f"{group[j]}" + self.type)
            v = torch.from_numpy(v)
            
            # 加载波形数据并调整维度顺序
            u = np.load(self.path_u_data + f"{group[j]}" + self.type)
            u = torch.from_numpy(u)
            u = u.permute(1, 2, 3, 0)  # 调整维度顺序
            
            a.append(v)
            b.append(u)
        
        # 堆叠单个样本为批次数据
        x = torch.stack(a, dim=0)
        x = torch.unsqueeze(x, dim=-1)  # 添加通道维度
        y = torch.stack(b, dim=0)
        
        return x, y