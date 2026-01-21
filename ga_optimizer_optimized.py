# -*- coding: utf-8 -*-
"""
优化后的遗传算法优化器
添加早停、更好的选择策略等
"""
import numpy as np
import random
from elm_model_optimized import ELM_Model_Optimized
import config_optimized as config


class GA_Optimizer_Optimized:
    """优化的遗传算法优化器"""
    
    def __init__(self, X_train, y_train, X_val, y_val):
        """
        初始化遗传算法优化器
        :param X_train: 训练特征
        :param y_train: 训练目标
        :param X_val: 验证特征
        :param y_val: 验证目标
        """
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        
        self.population_size = config.GA_PARAMS['population_size']
        self.generations = config.GA_PARAMS['generations']
        self.crossover_rate = config.GA_PARAMS['crossover_rate']
        self.mutation_rate = config.GA_PARAMS['mutation_rate']
        self.elitism_rate = config.GA_PARAMS['elitism_rate']
        self.early_stopping = config.GA_PARAMS.get('early_stopping', False)
        self.patience = config.GA_PARAMS.get('patience', 10)
        
        self.best_individual = None
        self.best_fitness = float('inf')
        self.fitness_history = []
        self.no_improvement_count = 0
        
    def create_individual(self):
        """
        创建个体（ELM参数）
        :return: [hidden_nodes, activation_index, C]
        """
        hidden_nodes = random.randint(
            config.ELM_PARAMS_RANGE['hidden_nodes'][0],
            config.ELM_PARAMS_RANGE['hidden_nodes'][1]
        )
        activation_index = random.randint(0, len(config.ELM_PARAMS_RANGE['activation']) - 1)
        
        # 添加正则化参数
        C_min, C_max = config.ELM_PARAMS_RANGE['C']
        C = random.uniform(C_min, C_max)
        
        return [hidden_nodes, activation_index, C]
    
    def create_population(self):
        """创建初始种群"""
        return [self.create_individual() for _ in range(self.population_size)]
    
    def fitness(self, individual):
        """
        计算适应度（验证集误差）
        :param individual: 个体参数
        :return: 适应度值（越小越好）
        """
        hidden_nodes, activation_index, C = individual
        activation = config.ELM_PARAMS_RANGE['activation'][activation_index]
        
        try:
            # 创建并训练ELM模型
            elm = ELM_Model_Optimized(
                hidden_nodes=hidden_nodes, 
                activation=activation,
                C=C
            )
            elm.fit(self.X_train, self.y_train)
            
            # 在验证集上预测
            y_pred = elm.predict(self.X_val)
            
            # 计算RMSE作为适应度
            rmse = np.sqrt(np.mean((self.y_val - y_pred) ** 2))
            
            # 添加复杂度惩罚（防止过拟合）
            complexity_penalty = hidden_nodes * 0.001
            
            return rmse + complexity_penalty
        except:
            # 如果训练失败，返回一个很大的值
            return float('inf')
    
    def select_parents(self, population, fitness_scores):
        """
        选择父代（锦标赛选择，比轮盘赌更稳定）
        :param population: 种群
        :param fitness_scores: 适应度分数
        :return: 选中的父代
        """
        tournament_size = 3
        selected = []
        
        for _ in range(2):
            # 随机选择tournament_size个个体
            tournament_indices = random.sample(range(len(population)), tournament_size)
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            
            # 选择适应度最好的
            winner_idx = tournament_indices[np.argmin(tournament_fitness)]
            selected.append(population[winner_idx])
        
        return selected
    
    def crossover(self, parent1, parent2):
        """
        交叉操作
        :param parent1: 父代1
        :param parent2: 父代2
        :return: 子代1, 子代2
        """
        if random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()
        
        # 多点交叉
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # 随机选择交叉点
        for i in range(len(parent1)):
            if random.random() < 0.5:
                child1[i], child2[i] = child2[i], child1[i]
        
        return child1, child2
    
    def mutate(self, individual):
        """
        变异操作
        :param individual: 个体
        :return: 变异后的个体
        """
        if random.random() > self.mutation_rate:
            return individual
        
        mutated = individual.copy()
        
        # 随机选择变异的基因
        gene_to_mutate = random.randint(0, len(individual) - 1)
        
        if gene_to_mutate == 0:
            # 变异隐藏层节点数
            mutated[0] = random.randint(
                config.ELM_PARAMS_RANGE['hidden_nodes'][0],
                config.ELM_PARAMS_RANGE['hidden_nodes'][1]
            )
        elif gene_to_mutate == 1:
            # 变异激活函数
            mutated[1] = random.randint(0, len(config.ELM_PARAMS_RANGE['activation']) - 1)
        else:
            # 变异正则化参数
            C_min, C_max = config.ELM_PARAMS_RANGE['C']
            mutated[2] = random.uniform(C_min, C_max)
        
        return mutated
    
    def optimize(self):
        """
        执行遗传算法优化
        :return: 最优参数
        """
        # 创建初始种群
        population = self.create_population()
        
        print(f"开始遗传算法优化（种群大小: {self.population_size}, 代数: {self.generations}）")
        
        for generation in range(self.generations):
            # 计算适应度
            fitness_scores = [self.fitness(ind) for ind in population]
            
            # 记录最佳个体
            best_idx = np.argmin(fitness_scores)
            current_best_fitness = fitness_scores[best_idx]
            
            if current_best_fitness < self.best_fitness:
                self.best_fitness = current_best_fitness
                self.best_individual = population[best_idx].copy()
                self.no_improvement_count = 0
            else:
                self.no_improvement_count += 1
            
            self.fitness_history.append(self.best_fitness)
            
            if (generation + 1) % 5 == 0:
                print(f"第 {generation + 1}/{self.generations} 代，"
                      f"最佳适应度: {self.best_fitness:.6f}, "
                      f"当前代最佳: {current_best_fitness:.6f}")
            
            # 早停检查
            if self.early_stopping and self.no_improvement_count >= self.patience:
                print(f"\n早停：连续{self.patience}代无改进，停止优化")
                break
            
            # 精英保留
            elite_count = max(1, int(self.population_size * self.elitism_rate))
            elite_indices = np.argsort(fitness_scores)[:elite_count]
            elite = [population[i] for i in elite_indices]
            
            # 生成新种群
            new_population = elite.copy()
            
            while len(new_population) < self.population_size:
                # 选择
                parents = self.select_parents(population, fitness_scores)
                
                # 交叉
                child1, child2 = self.crossover(parents[0], parents[1])
                
                # 变异
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)
                
                new_population.extend([child1, child2])
            
            population = new_population[:self.population_size]
        
        print(f"\n优化完成！")
        print(f"最佳参数: {self.best_individual}")
        print(f"最佳适应度: {self.best_fitness:.6f}")
        
        return self.get_best_params()
    
    def get_best_params(self):
        """获取最优参数"""
        if self.best_individual is None:
            return None
        
        hidden_nodes, activation_index, C = self.best_individual
        activation = config.ELM_PARAMS_RANGE['activation'][activation_index]
        
        return {
            'hidden_nodes': int(hidden_nodes),
            'activation': activation,
            'C': C
        }
    
    def plot_fitness_history(self):
        """绘制适应度历史"""
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 6))
        plt.plot(self.fitness_history, linewidth=2)
        plt.xlabel('代数')
        plt.ylabel('最佳适应度（RMSE）')
        plt.title('遗传算法优化过程')
        plt.grid(True, alpha=0.3)
        plt.savefig('ga_optimization_history.png', dpi=300, bbox_inches='tight')
        print("优化历史图已保存为: ga_optimization_history.png")
