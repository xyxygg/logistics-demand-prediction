# -*- coding: utf-8 -*-
"""
遗传算法优化模块
"""
import numpy as np
import random
from elm_model import ELM_Model
import config


class GA_Optimizer:
    """遗传算法优化器，用于优化ELM参数"""
    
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
        
        self.best_individual = None
        self.best_fitness = float('inf')
        self.fitness_history = []
        
    def create_individual(self):
        """
        创建个体（ELM参数）
        :return: [hidden_nodes, activation_index]
        """
        hidden_nodes = random.randint(
            config.ELM_PARAMS_RANGE['hidden_nodes'][0],
            config.ELM_PARAMS_RANGE['hidden_nodes'][1]
        )
        activation_index = random.randint(0, len(config.ELM_PARAMS_RANGE['activation']) - 1)
        return [hidden_nodes, activation_index]
    
    def create_population(self):
        """创建初始种群"""
        return [self.create_individual() for _ in range(self.population_size)]
    
    def fitness(self, individual):
        """
        计算适应度（验证集误差）
        :param individual: 个体参数
        :return: 适应度值（越小越好）
        """
        hidden_nodes, activation_index = individual
        activation = config.ELM_PARAMS_RANGE['activation'][activation_index]
        
        # 创建并训练ELM模型
        elm = ELM_Model(hidden_nodes=hidden_nodes, activation=activation)
        elm.fit(self.X_train, self.y_train)
        
        # 在验证集上预测
        y_pred = elm.predict(self.X_val)
        
        # 计算RMSE作为适应度
        rmse = np.sqrt(np.mean((self.y_val - y_pred) ** 2))
        
        return rmse
    
    def select_parents(self, population, fitness_scores):
        """
        选择父代（轮盘赌选择）
        :param population: 种群
        :param fitness_scores: 适应度分数
        :return: 选中的父代
        """
        # 适应度越小越好，转换为选择概率（取倒数）
        max_fitness = max(fitness_scores)
        fitness_inv = [max_fitness - f + 1e-10 for f in fitness_scores]
        total = sum(fitness_inv)
        probabilities = [f / total for f in fitness_inv]
        
        # 轮盘赌选择
        selected = []
        for _ in range(2):
            r = random.random()
            cumsum = 0
            for i, prob in enumerate(probabilities):
                cumsum += prob
                if r <= cumsum:
                    selected.append(population[i])
                    break
        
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
        
        # 单点交叉
        child1 = [parent1[0], parent2[1]]
        child2 = [parent2[0], parent1[1]]
        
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
        
        # 随机变异
        if random.random() < 0.5:
            # 变异隐藏层节点数
            mutated[0] = random.randint(
                config.ELM_PARAMS_RANGE['hidden_nodes'][0],
                config.ELM_PARAMS_RANGE['hidden_nodes'][1]
            )
        else:
            # 变异激活函数
            mutated[1] = random.randint(0, len(config.ELM_PARAMS_RANGE['activation']) - 1)
        
        return mutated
    
    def optimize(self):
        """
        执行遗传算法优化
        :return: 最优参数
        """
        # 创建初始种群
        population = self.create_population()
        
        for generation in range(self.generations):
            # 计算适应度
            fitness_scores = [self.fitness(ind) for ind in population]
            
            # 记录最佳个体
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < self.best_fitness:
                self.best_fitness = fitness_scores[best_idx]
                self.best_individual = population[best_idx].copy()
            
            self.fitness_history.append(self.best_fitness)
            
            if (generation + 1) % 10 == 0:
                print(f"第 {generation + 1}/{self.generations} 代，最佳适应度: {self.best_fitness:.6f}")
            
            # 精英保留
            elite_count = int(self.population_size * self.elitism_rate)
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
        
        print(f"\n优化完成！最佳参数: {self.best_individual}, 适应度: {self.best_fitness:.6f}")
        return self.get_best_params()
    
    def get_best_params(self):
        """获取最优参数"""
        if self.best_individual is None:
            return None
        
        hidden_nodes, activation_index = self.best_individual
        activation = config.ELM_PARAMS_RANGE['activation'][activation_index]
        
        return {
            'hidden_nodes': hidden_nodes,
            'activation': activation
        }
