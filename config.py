# -*- coding: utf-8 -*-
"""
配置文件
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据路径
DATA_DIR = os.path.join(BASE_DIR, 'data')
DATA_FILE = os.path.join(DATA_DIR, 'logistics_data.csv')

# 模型参数
# 灰色模型参数
GRAY_MODEL_PARAMS = {
    'development_coefficient': None,  # 发展系数，由模型计算得出
    'grey_action': None  # 灰色作用量，由模型计算得出
}

# KPCA参数
KPCA_PARAMS = {
    'kernel': 'rbf',  # 核函数类型：'rbf', 'poly', 'linear'
    'gamma': 1.0,     # RBF核参数
    'n_components': None  # 主成分数量，根据累积贡献率确定
}

# 遗传算法参数
GA_PARAMS = {
    'population_size': 50,    # 种群大小
    'generations': 100,       # 迭代次数
    'crossover_rate': 0.8,   # 交叉概率
    'mutation_rate': 0.1,    # 变异概率
    'elitism_rate': 0.1      # 精英保留比例
}

# ELM参数范围（由GA优化）
ELM_PARAMS_RANGE = {
    'hidden_nodes': (10, 100),  # 隐藏层节点数范围
    'activation': ['sigmoid', 'tanh', 'relu']  # 激活函数
}

# 数据分割
TRAIN_RATIO = 0.8  # 训练集比例

# 评估指标
METRICS = ['MAE', 'RMSE', 'MAPE', 'R2']
