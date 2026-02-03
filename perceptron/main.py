import numpy as np

# 权重
W = 0.5

# 与门 逻辑
def AND(x1, x2):
    x = np.array([x1, x2])
    # 权重数组
    w = np.array([W, W])
    # 偏置 - 需要足够大的负值以确保只有当两个输入都为1时才输出1
    b = -0.7
    # 计算
    tmp = np.sum(w * x) + b
    if tmp > 0:
        return 1
    else:
        return 0

# 与非门逻辑 - 使用正值权重
def NAND(x1, x2):
    x = np.array([x1, x2])
    # 权重 和 偏置 与 AND 不同
    w = np.array([W, W])  # 改为正值
    b = -0.7  # 负偏置
    tmp = np.sum(w * x) + b
    if tmp > 0:
        return 0
    else:
        return 1

# 或门 逻辑
def OR(x1, x2):
    x = np.array([x1, x2])
    w = np.array([W, W])
    b = -0.2
    tmp = np.sum(w * x) + b
    if tmp > 0:
        return 1
    else:
        return 0
    
# 异或门 逻辑
def XOR(x1, x2):
    s1 = NAND(x1, x2)  # 当x1和x2都为1时，输出0；否则输出1
    s2 = OR(x1, x2)    # 当x1和x2都为0时，输出0；否则输出1
    y = AND(s1, s2)    # 只有当s1=1且s2=1时输出1，即x1和x2不同
    return y

if __name__ == '__main__':
    # 测试
    print("XOR(0, 0):", XOR(0, 0))  # 应该输出 0
    print("XOR(0, 1):", XOR(0, 1))  # 应该输出 1
    print("XOR(1, 0):", XOR(1, 0))  # 应该输出 1
    print("XOR(1, 1):", XOR(1, 1))  # 应该输出 0
