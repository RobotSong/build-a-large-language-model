# 导入必要的库
import torch
import torch.nn as nn

# 定义自注意力机制类v1版本
class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        """
        初始化自注意力机制
        
        参数:
            d_in: 输入维度
            d_out: 输出维度
        """
        # 调用父类构造函数
        super().__init__()
        # 初始化查询权重矩阵，用于计算查询向量
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        # 初始化键权重矩阵，用于计算键向量
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        # 初始化值权重矩阵，用于计算值向量
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        """
        前向传播函数
        
        参数:
            x: 输入张量，形状为(batch_size, seq_len, embed_dim)
            
        返回:
            context_vec: 上下文向量，形状为(batch_size, seq_len, d_out)
        """
        # 计算键向量：将输入x与键权重矩阵相乘
        keys = x @ self.W_key
        # 计算查询向量：将输入x与查询权重矩阵相乘
        queries = x @ self.W_query
        # 计算值向量：将输入x与值权重矩阵相乘
        values = x @ self.W_value
        # 计算注意力分数：查询向量与键向量转置相乘
        attn_scores = queries @ keys.transpose(-2, -1) # omega
        # 归一化：使用softmax函数将注意力分数转换为概率分布
        # 对最后一维进行softmax操作，同时对键的维度开方以缩放点积
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1
        )
        # 计算上下文向量：注意力权重与值向量相乘
        context_vec = attn_weights @ values
        # 返回上下文向量
        return context_vec

if __name__ == '__main__':
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89], # Your     (x^1)
        [0.55, 0.87, 0.66], # journey  (x^2)
        [0.57, 0.85, 0.64], # starts   (x^3)
        [0.22, 0.58, 0.33], # with     (x^4)
        [0.77, 0.25, 0.10], # one      (x^5)
        [0.05, 0.80, 0.55]] # step     (x^6)
        )
    d_in = inputs.shape[1] # the input embedding size, d=3
    d_out = 2 # the output embedding size, d=2
    torch.manual_seed(123)
    # 创建一个自注意力机制实例
    sa_v1 = SelfAttention_v1(d_in, d_out)
    print(sa_v1(inputs))
