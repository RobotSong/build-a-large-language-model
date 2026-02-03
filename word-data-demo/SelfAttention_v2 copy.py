# MaskAttention_v1.py
# 导入必要的库
import torch
import torch.nn as nn

# 定义因果注意力机制类v 1版本
class MaskAttention_v1(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        """
        初始化自注意力机制
        
        参数:
            d_in: 输入维度
            d_out: 输出维度
            qkv_bias: 是否使用偏置项，默认为False
        """
        # 调用父类nn.Module的构造函数
        super().__init__()
        
        # 初始化查询权重矩阵，用于将输入转换为查询向量
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        
        # 初始化键权重矩阵，用于将输入转换为键向量
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        
        # 初始化值权重矩阵，用于将输入转换为值向量
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        """
        前向传播函数
        
        参数:
            x: 输入张量，形状为(batch_size, seq_len, embed_dim)
            
        返回:
            context_vec: 上下文向量，形状为(batch_size, seq_len, d_out)
        """
        # 将输入x通过键权重矩阵转换为键向量
        keys = self.W_key(x)
        
        # 将输入x通过查询权重矩阵转换为查询向量
        queries = self.W_query(x)
        
        # 将输入x通过值权重矩阵转换为值向量
        values = self.W_value(x)
        
        # 计算注意力分数：查询向量与键向量的点积
        attn_scores = queries @ keys.T
        
        # 归一化：使用softmax函数将注意力分数转换为概率分布
        # 对最后一维进行softmax操作，同时对键的维度开方以缩放点积
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1  # 除以根号dk以防止softmax饱和
        )
        context_length = attn_weights.shape[0]

        # 生成简单 因果掩码 
        mask_simple = torch.tril(torch.ones(context_length, context_length))
        mask_simple = attn_scores * mask_simple
        print(mask_simple)

        # 计算上下文向量：注意力权重与值向量相乘
        context_vec = attn_weights @ values
        
        # 返回上下文向量
        return context_vec

if __name__ == '__main__':
    # 创建示例输入数据，模拟一批单词嵌入向量
    inputs = torch.tensor(
        [[0.43, 0.15, 0.89], # Your     (x^1)
        [0.55, 0.87, 0.66], # journey  (x^2)
        [0.57, 0.85, 0.64], # starts   (x^3)
        [0.22, 0.58, 0.33], # with     (x^4)
        [0.77, 0.25, 0.10], # one      (x^5)
        [0.05, 0.80, 0.55]] # step     (x^6)
        )
    
    # 获取输入嵌入维度
    d_in = inputs.shape[1] # the input embedding size, d=3
    
    # 设置输出嵌入维度
    d_out = 2 # the output embedding size, d=2
    
    # 设置随机种子以确保结果可重现
    torch.manual_seed(789)
    
    # 创建一个因果注意力机制实例
    atte = MaskAttention_v1(d_in, d_out)
    
    # 执行前向传播并打印结果
    print(atte(inputs))