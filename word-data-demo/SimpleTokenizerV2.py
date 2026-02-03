import re

def read_data():
    # 打开文件， 读取文件所有内容
    with open("the-verdict.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    print("Total number of characert:", len(raw_text))
    return raw_text

# 使用正则表达式 分词
def split_text(text):
    result = re.split(r'([,.:?_!"()\']|--|\s)', text)
    result = [item.strip() for item in result if item.strip()]
    return result

## 简单的文本分词器
class SimpleTokenizerV2:
    def __init__(self, vocab) -> None:
        # 词元 到 词元ID 的映射
        self.str_to_int = vocab
        # 词元ID 到 词元 的映射
        self.int_to_str = { i:s for s, i in vocab.items() }
    
    def encode(self, text):
        preprocessed = split_text(text)
        ## 将不存在词汇表的词元转换为 <|unk|>
        preprocessed = [item if item in self.str_to_int else "<|unk|>" for item in preprocessed]
        ids = [self.str_to_int[token] for token in preprocessed]
        return ids

    def decode(self, ids):
        ## 词元 转换回 文本
        text = " ".join([self.int_to_str[i] for i in ids ])
        # 移除特定标点符号前空格
        # 处理前："hello , world ."
        # 处理后："hello, world."
        text = re.sub(r'\s+([,.?!"()\'])', r'\1', text)
         # 去除首尾空格
        text = text.strip()
        return text


if __name__ == "__main__":
    txt_data = read_data()
    preprocessed = split_text(txt_data)
    # 创建一个包含所有唯一词元，并且按照字母的顺序排列
    all_words = sorted(set(preprocessed))
    all_words.extend(["<|unk|>", "<|endoftext|>"])
    # 创建词汇表
    vocab = {token:integer for integer, token in enumerate(all_words)}
    for i, token in enumerate(list(vocab.items())[-5:]):
        print(i, token)
    tokenizer = SimpleTokenizerV2(vocab)
    text = """"It's the last he painted, you know, Hello"
        Mrs. Gisburn said with pardonable pride. its a beautiful day.
    """
    text1 = "this is a test"
    # 添加结束标记, 并且结束表示后面需要有空格，否决分词失败
    text = "<|endoftext|> ".join((text, text1))
    print(text)
    ids = tokenizer.encode(text)
    print(ids)
    print(tokenizer.decode(ids))
