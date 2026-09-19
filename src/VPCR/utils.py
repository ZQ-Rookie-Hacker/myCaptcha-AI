import torch


# 字符集(全局共享):生成器、训练、识别服务、预测都从这里取,保证标签口径一致。
# 注意不要对 label 做大小写转换——模型区分大小写。
CHAR_SET = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'


class strLabelConverter(object):
    """字符 <-> 索引转换器(与 Digital-Letters-OCR 一致)。

    0 留给 CTC blank;chars 中第 i 个字符映射到 i+1(1..N)。
    decode(idx) 用 chars[idx-1] 反查,当 idx=0(blank) 时取 chars 末位 '-' 占位,
    靠 Python 负索引天然完成 blank 归位。
    """

    def __init__(self, chars, ignore_case=False):
        self.chars = chars
        self.ignore_case = ignore_case
        self.chars = (chars.lower() if ignore_case else chars) + '-'  # '-' 作 blank 占位
        self.dict = {ch: i + 1 for i, ch in enumerate(self.chars)}

    def encode(self, text):
        """字符 -> 索引(批量支持)"""
        if isinstance(text, str):
            text = [self.dict.get(ch.lower() if self.ignore_case else ch) for ch in text]
            length = [len(text)]
        elif isinstance(text, list):
            length = [len(s) for s in text]
            text, _ = self.encode(''.join(text))
        return torch.IntTensor(text), torch.IntTensor(length)

    def decode(self, t, length, raw=False):
        """索引 -> 字符;raw=True 不去重不删 blank"""
        if length.numel() == 1:
            length = length[0]
            assert t.numel() == length, 'length mismatch'
            if raw:
                return ''.join([self.chars[i - 1] for i in t])
            chars = []
            for i in range(length):
                if t[i] != 0 and not (i > 0 and t[i - 1] == t[i]):
                    chars.append(self.chars[t[i] - 1])
            return ''.join(chars)
        else:
            assert t.numel() == length.numel(), 'length mismatch'
            out, idx = [], 0
            for l in length:
                out.append(self.decode(t[idx:idx + l], torch.IntTensor([l]), raw=raw))
                idx += l
            return out