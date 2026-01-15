# 基于灰色理论和KPCA-GA-ELM的河源市物流需求预测

## 项目简介

本项目基于灰色理论、核主成分分析(KPCA)、遗传算法(GA)和极限学习机(ELM)的混合模型，用于预测河源市物流需求。

## 安装依赖

在运行程序之前，需要先安装以下Python包：

```bash
pip install numpy pandas scikit-learn matplotlib
```

或者使用requirements.txt：

```bash
pip install -r requirements.txt
```

**注意**：如果网络较慢，可以尝试：
- 使用国内镜像源：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple numpy pandas scikit-learn matplotlib`
- 或者使用其他镜像源

## 使用方法

1. **准备数据文件**（可选）：
   - 将河源市物流相关数据保存为CSV格式，放在`data/logistics_data.csv`
   - 数据格式示例：
     ```csv
     year,GDP,population,industry_output,retail_sales,logistics_demand
     2010,1000,500,800,600,1200
     2011,1050,510,820,610,1250
     ...
     ```

2. **运行主程序**：
   ```bash
   python main.py
   ```

3. **如果没有数据文件**，程序会自动创建示例数据用于测试。

## 项目结构

```
├── config.py              # 配置文件
├── data_loader.py         # 数据加载和预处理
├── gray_model.py          # 灰色GM(1,1)模型
├── kpca_module.py         # KPCA降维模块
├── ga_optimizer.py        # 遗传算法优化模块
├── elm_model.py           # ELM模型模块
├── model_evaluator.py     # 模型评估模块
├── main.py                # 主程序
├── requirements.txt       # 依赖包
├── README.md             # 说明文档
└── data/                 # 数据文件夹（自动创建）
    └── logistics_data.csv
```

## 模型说明

1. **灰色GM(1,1)模型**：用于处理小样本、信息不完全的数据
2. **KPCA降维**：使用核主成分分析降低特征维度
3. **遗传算法(GA)**：优化ELM模型的超参数
4. **ELM模型**：极限学习机进行最终预测

## 输出结果

程序运行后会生成：
- `prediction_results.png`：预测结果可视化图
- `prediction_results.csv`：详细的预测结果数据

## 评估指标

- MAE (平均绝对误差)
- RMSE (均方根误差)
- MAPE (平均绝对百分比误差)
- R² (决定系数)

## 注意事项

1. 确保已安装所有依赖包
2. 数据文件格式要正确，包含必要的特征列和目标变量列
3. 可以根据实际情况调整`config.py`中的参数
4. 遗传算法优化可能需要较长时间，可以调整`GA_PARAMS`中的迭代次数

## 常见问题

### 1. ModuleNotFoundError
如果出现 `ModuleNotFoundError: No module named 'numpy'` 等错误，说明依赖包未安装，请先安装依赖包。

### 2. 网络超时
如果安装依赖包时出现网络超时，可以：
- 使用国内镜像源
- 检查网络连接
- 分步安装各个包

### 3. 数据文件不存在
如果数据文件不存在，程序会自动创建示例数据用于测试。

## 作者

数据科学与大数据技术专业 - 毕业设计项目
