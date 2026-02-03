import sys, os
# 为了导入父目录中的文件而进行的设定
# 获取当前脚本所在目录，并添加到系统路径
script_dir = os.path.dirname(os.path.abspath(__file__))  # 获取当前脚本的绝对路径
parent_dir = os.path.dirname(script_dir)  # 获取父目录（即base目录）
sys.path.append(parent_dir)  # 添加到系统路径

import numpy as np

from dataset.mnist import load_mnist
import pickle

from common.functions import sigmoid, softmax

# 获取测试数据
def get_data():
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, flatten=True, one_hot_label=False)
    
    return x_test, t_test


def init_network():
    # with open("sample_weight.pkl", 'rb') as f:
    with open("trained_weights.pkl", 'rb') as f:
        network = pickle.load(f)
    return network

# 预测数据
def predict(network, x):
    W1, W2, W3 = network['W1'], network['W2'], network['W3']
    b1, b2, b3 = network['b1'], network['b2'], network['b3']

    a1 = np.dot(x, W1) + b1
    z1 = sigmoid(a1)
    a2 = np.dot(z1, W2) + b2
    z2 = sigmoid(a2)
    a3 = np.dot(z2, W3) + b3

    y = softmax(a3)

    return y

if __name__ == '__main__':
    x, t = get_data()
    network = init_network()
    # 推理正确的总数
    accuracy_cnt = 0
    for i in range(len(x)):
        y = predict(network, x[i])
        # 获取概率最高的元素索引
        p = np.argmax(y)
        if p == t[i]:
            accuracy_cnt += 1
    # 使用作者的 权重文件 结果： Accurary:0.9352
    # 使用自己创建的 权重文件 结果： Accurary:0.9746
    print('Accurary:' + str(float(accuracy_cnt / len(x))))