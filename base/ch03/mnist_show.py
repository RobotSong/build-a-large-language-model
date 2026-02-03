import sys, os
# 为了导入父目录中的文件而进行的设定
# 获取当前脚本所在目录，并添加到系统路径
script_dir = os.path.dirname(os.path.abspath(__file__))  # 获取当前脚本的绝对路径
parent_dir = os.path.dirname(script_dir)  # 获取父目录（即base目录）
sys.path.append(parent_dir)  # 添加到系统路径

import numpy as np

from dataset.mnist import load_mnist

from PIL import Image

def img_show(img):
    # 将输入的图像数据转换为无符号8位整数格式（取值范围0-255）。这是因为图像像素值通常以这种方式表示，如果原数据是浮点型（如经过归一化处理后），需要转回整型才能正确显示
    i8 = np.uint8(img)
    # 打印转换后数组的形状，比如对于MNIST数据，通常是(28, 28)，表示28×28像素的图像
    print(i8.shape)
    pil_img = Image.fromarray(i8)
    pil_img.show()




if __name__ == "__main__":
    # 获取数据集 flatten 读入的图像是以一列（一维）NumPy 数组的形式保存
    (x_train, t_train), (x_test, t_test) = load_mnist(normalize=False, flatten=True)
    img = x_train[0]
    # 图像的结果
    lable = t_train[0]
    print(lable)

    print(img.shape) # (784, )
    # 把图像变回原来的形式
    img = img.reshape(28, 28)
    print(img.shape)
    img_show(img)