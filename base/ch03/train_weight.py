# coding: utf-8
import sys, os
# 为了导入父目录中的文件而进行的设定
# 获取当前脚本所在目录，并添加到系统路径
script_dir = os.path.dirname(os.path.abspath(__file__))  # 获取当前脚本的绝对路径
parent_dir = os.path.dirname(script_dir)  # 获取父目录（即base目录）
sys.path.append(parent_dir)  # 添加到系统路径

import numpy as np
from dataset.mnist import load_mnist
import pickle
from common.functions import sigmoid, sigmoid_grad, softmax, cross_entropy_error

def init_network_with_random_weights(input_size=784, hidden_size=50, output_size=10):
    """
    初始化具有随机权重的神经网络
    """
    network = {}
    
    # 使用小的随机数初始化权重（使用标准差较小的正态分布）
    network['W1'] = np.random.randn(input_size, hidden_size) * 0.1
    network['b1'] = np.zeros(hidden_size)
    network['W2'] = np.random.randn(hidden_size, hidden_size) * 0.1
    network['b2'] = np.zeros(hidden_size)
    network['W3'] = np.random.randn(hidden_size, output_size) * 0.1
    network['b3'] = np.zeros(output_size)
    
    return network

def predict(network, x):
    """
    前向传播预测
    """
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, W3) + b3
    y = softmax(a3)

    return y

def numerical_gradient(network, x, t):
    """
    计算数值梯度
    """
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']
    
    loss_W = lambda W: cross_entropy_error(predict(network, x), t)
    
    grads = {}
    grads['W1'] = numerical_diff(lambda: loss_W(network['W1']), W1)
    grads['b1'] = numerical_diff(lambda: loss_W(network['b1']), b1)
    grads['W2'] = numerical_diff(lambda: loss_W(network['W2']), W2)
    grads['b2'] = numerical_diff(lambda: loss_W(network['b2']), b2)
    grads['W3'] = numerical_diff(lambda: loss_W(network['W3']), W3)
    grads['b3'] = numerical_diff(lambda: loss_W(network['b3']), b3)
    
    return grads

def numerical_diff(f, x):
    """
    数值微分
    """
    h = 1e-4
    return (f(x + h) - f(x - h)) / (2 * h)

def gradient(network, x_batch, t_batch):
    """
    使用反向传播计算梯度
    """
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']
    
    grads = {}
    
    batch_num = x_batch.shape[0]

    # forward
    A1 = np.dot(x_batch, W1) + b1
    Z1 = sigmoid(A1)
    A2 = np.dot(Z1, W2) + b2
    Z2 = sigmoid(A2)
    A3 = np.dot(Z2, W3) + b3
    Y = softmax(A3)

    # backward
    dY = (Y - t_batch) / batch_num

    # W3, b3
    grads['W3'] = np.dot(Z2.T, dY)
    grads['b3'] = np.sum(dY, axis=0)

    # W2, b2
    dZ2 = np.dot(dY, W3.T)
    dA2 = sigmoid_grad(A2) * dZ2
    grads['W2'] = np.dot(Z1.T, dA2)
    grads['b2'] = np.sum(dA2, axis=0)

    # W1, b1
    dZ1 = np.dot(dA2, W2.T)
    dA1 = sigmoid_grad(A1) * dZ1
    grads['W1'] = np.dot(x_batch.T, dA1)
    grads['b1'] = np.sum(dA1, axis=0)

    return grads

def train_neural_network():
    """
    训练神经网络主函数
    """
    print("正在加载MNIST数据集...")
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=True)

    train_size = x_train.shape[0]
    batch_size = 128  # 批次大小
    learning_rate = 0.1  # 学习率
    epochs = 100  # 训练轮数
    
    print(f"训练数据大小: {train_size}")
    print(f"批次大小: {batch_size}")
    print(f"学习率: {learning_rate}")
    print(f"训练轮数: {epochs}")
    
    # 初始化网络
    network = init_network_with_random_weights()
    
    train_losses = []
    
    iter_per_epoch = max(train_size // batch_size, 1)
    total_iterations = epochs * iter_per_epoch
    
    print("开始训练...")
    
    for i in range(total_iterations):
        # 随机选择批次数据
        batch_mask = np.random.choice(train_size, batch_size)
        x_batch = x_train[batch_mask]
        t_batch = t_train[batch_mask]
        
        # 计算梯度
        grads = gradient(network, x_batch, t_batch)
        
        # 更新参数
        for key in ['W1', 'b1', 'W2', 'b2', 'W3', 'b3']:
            network[key] -= learning_rate * grads[key]
        
        # 记录损失
        loss = cross_entropy_error(predict(network, x_batch), t_batch)
        train_losses.append(loss)
        
        # 显示进度
        if i % iter_per_epoch == 0:
            epoch = i // iter_per_epoch
            # 循环训练
            accuracy = calculate_accuracy(network, x_test, t_test)
            print(f"Epoch {epoch}: loss = {loss:.6f}, accuracy = {accuracy:.4f}")
    
    print("训练完成！")
    
    # 最终测试精度
    final_accuracy = calculate_accuracy(network, x_test, t_test)
    print(f"最终测试精度: {final_accuracy:.4f}")
    
    return network

def calculate_accuracy(network, x, t):
    """
    计算准确率
    """
    # 如果标签是一热编码，则转换为数字标签
    if t.ndim != 1:
        t = np.argmax(t, axis=1)
    
    acc_cnt = 0
    for i in range(len(x)):
        y = predict(network, x[i])
        p = np.argmax(y)
        if p == t[i]:
            acc_cnt += 1

    return float(acc_cnt) / len(x)

def save_network_weights(network, filepath="trained_weights.pkl"):
    """
    保存训练好的网络权重
    """
    with open(filepath, 'wb') as f:
        pickle.dump(network, f)
    print(f"权重已保存到 {filepath}")

if __name__ == '__main__':
    # 训练网络
    trained_network = train_neural_network()
    
    # 保存权重
    save_network_weights(trained_network, "trained_weights.pkl")
    
    print("训练完成！权重已保存为 trained_weights.pkl")
