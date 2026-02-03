import sys, os
# 为了导入父目录中的文件而进行的设定
# 获取当前脚本所在目录，并添加到系统路径
script_dir = os.path.dirname(os.path.abspath(__file__))  # 获取当前脚本的绝对路径
print(script_dir)
parent_dir = os.path.dirname(script_dir)  # 获取父目录（即base目录）
print(parent_dir)
sys.path.append(parent_dir)  # 添加到系统路径


from dataset.mnist import load_mnist

if __name__ == '__main__':
    (x_train, t_train), (x_test, t_test) = load_mnist(flatten=True, normalize=True)
    print(x_train.shape)
    print(t_train.shape)
    print(x_test.shape)
    print(t_test.shape)
