import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from Adam import Adam  # 自定义Adam优化器
from timeit import default_timer
from loss_HFNO import *  # 自定义工具函数
from data_loader import dataload  # 自定义数据加载器
import matplotlib.pyplot as plt
from model import fft_3d,fft_3d_high,FNO_3d_high
from config import TRAINING_CONFIG,MODEL_CONFIG,DATA_CONFIG,DATA_PATH


# 模型保存路径
path_model = DATA_PATH['path_model']

# 训练参数配置
ntrain = TRAINING_CONFIG['ntrain']  # 训练样本数
ntest = TRAINING_CONFIG['ntest']    # 测试样本数

# 傅里叶模式参数
m = MODEL_CONFIG['m']   # 基础模式数
m_h = MODEL_CONFIG['m_h']  # 高频模式数
modes1 = modes2 = modes3 = m
modes1_h = modes2_h = modes3_h = m_h

# 网络宽度参数
width1 = MODEL_CONFIG['width1']
width2 = MODEL_CONFIG['width2']
tn = DATA_CONFIG['tn']

# 卷积参数
kernel_size = MODEL_CONFIG['kernel_size']
batchsize = TRAINING_CONFIG['batch_size']

# 训练超参数
epochs = TRAINING_CONFIG['epochs']
learning_rate = TRAINING_CONFIG['learning_rate']      # 学习率
scheduler_step = TRAINING_CONFIG['scheduler_step']      # 学习率衰减步长
scheduler_gamma = TRAINING_CONFIG['scheduler_gamma']     # 学习率衰减率

# 设备配置
device = torch.device('cuda')

# 模型初始化
model = FNO_3d_high(
    modes1=modes1, modes2=modes2, modes3=modes3,
    modes1_h=modes1_h, modes2_h=modes2_h, modes3_h=modes3_h,
    width1=width1, width2=width2, width3=tn, kernel_size=kernel_size
).cuda()
print("模型已移动到GPU")

# 优化器和学习率调度器
optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4, amsgrad=False)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)

# 损失函数初始化
Loss = Lp_causality(dim=3, p=2)

# 数据加载器
dat = dataload(batchsize=batchsize, n=ntrain)
tes = dataload(batchsize=batchsize, n=ntest)

# 打印模型参数数量
print("开始训练")
print(f"可学习的参数数量: {count_params(model)}")

# 训练记录列表
train_l2_data = []  # 训练损失记录
test_l2_data = []   # 测试损失记录
train_l2_0 = []     # 基础训练损失记录

# 训练循环
for ep in range(epochs):
    # 清理GPU缓存
    torch.cuda.empty_cache()
    
    # 训练模式
    model.train()
    t1 = default_timer()  # 开始计时
    
    train_l2 = 0
    train_l2_00 = 0
    
    # 随机分组训练数据
    groups = dat.rand()
    
    # 批次训练
    for i in range(ntrain // batchsize):
        x, y = dat.data(group=groups[i])
        x, y = x.cuda(), y.cuda()
        
        # 前向传播
        out = model(x)
        
        # 梯度清零
        optimizer.zero_grad()
        
        # 损失计算
        l2 = Loss.diff_w(out, y)    # 加权因果损失
        l2_0 = Loss.diff_0(out, y)  # 基础相对损失
        
        # 反向传播
        l2.backward()
        optimizer.step()

        # 损失累加
        train_l2 += l2.item()
        train_l2_00 += l2_0.item()

    # 学习率调整
    scheduler.step()

    # 评估模式
    model.eval()
    test_l2 = 0

    # 顺序分组测试数据
    ord = tes.order(nn=ntrain)
    
    # 测试集评估
    with torch.no_grad():
        for i in range(ntest // batchsize):
            x, y = tes.data(group=ord[i])
            x, y = x.cuda(), y.cuda()
            out = model(x)
            test_l2 += Loss.diff_0(out, y).item()
    
    # 计算平均损失
    train_l2 /= (ntrain // batchsize)
    test_l2 /= (ntest // batchsize)
    train_l2_00 /= (ntrain // batchsize)

    # 记录损失
    train_l2_data.append(train_l2)
    test_l2_data.append(test_l2)
    train_l2_0.append(train_l2_00)
    
    # 计时结束
    t2 = default_timer()
    
    # 打印训练进度
    print(f"第{ep}次训练, 时间{t2-t1:.2f}秒, 训练集L2范数{train_l2:.6f}, "
          f"训练集L2_0范数{train_l2_00:.6f}, 测试集L2_0范数{test_l2:.6f}")

# 保存训练好的模型
torch.save(model, path_model)

# 转换损失记录为numpy数组
train_l2_data = np.array(train_l2_data)
test_l2_data = np.array(test_l2_data)
train_l2_0 = np.array(train_l2_0)

# 损失保存路径
path_train_l2 = DATA_PATH['path_train_l2']
path_test_l2 = DATA_PATH['path_test_l2']
path_train_l2_0 = DATA_PATH['path_train_l2_0']

# 保存损失数据
print("记录损失函数值")
np.save(path_train_l2, train_l2_data)
np.save(path_test_l2, test_l2_data)
np.save(path_train_l2_0, train_l2_0)