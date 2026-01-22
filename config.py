# -*- coding: utf-8 -*-
# 项目路径配置

# 模型超参数
MODEL_CONFIG = {
    'width1': 128,
    'width2': 256,
    'tn': 100,
    'kernel_size': 1,
    'm': 8,
    'm_h': 4,
}

# 训练超参数
TRAINING_CONFIG = {
    'epochs': 500,
    'batch_size': 8,
    'learning_rate': 1e-3,
    'device': 'cuda',      # 或 'cpu'
    'ntrain': 400,
    'ntest': 40,
    'scheduler_step': 100,
    'scheduler_gamma': 0.5,

}

# 数据集参数
DATA_CONFIG = {
    'tn': 100,
}

# 数据路径配置
DATA_PATH = {
    'path_model': r"results/data/model/FNO_3d_.pth",
    'path_train_l2': r"results/data/train_l2/FNO_3d_train_l2.npy",
    'path_test_l2': r"results/data/test_l2/FNO_3d_test_l2.npy",
    'path_train_l2_0': r"results/data/train_l2_0/FNO_3d_train_l2_0.npy",
}