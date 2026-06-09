"""
自定义分词器
    分词、构建词表
"""
import jieba
from tqdm import tqdm

jieba.setLogLevel(jieba.logging.WARNING)

class JiebaTokenizer:
    unk_token = '<unk>'

    def __init__(self, vocab_list):
        """
        初始化tokenizer

        :param vocab_list: 词表列表
        """
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        # 建立词到索引映射
        self.word2index = {word: index for index, word in enumerate(vocab_list)}
        # 建立索引到词映射
        self.index2word = {index: word for index, word in enumerate(vocab_list)}
        # 获取未知词索引
        self.unk_token_index = self.word2index[self.unk_token]

    @staticmethod
    def tokenize(setence):
        """
        对句子分词

        :param setence: 输入句子
        :return: 分词后的token列表
        """
        return jieba.cut(setence, True)

    def build_vocab(cls, setences, vocab_file):
        """
        构建词表并保存到文件

        :param setences: 句子列表
        :param vocab_file: 保存的词表文件路径
        """
        unique_set = set()
        for sentence in tqdm(setences, desc='分词'):
            # 收集所有唯一词
            for word in cls.tokenize(sentence):
                unique_set.add(word)

        # <unk>放在词表首位
        vocab_list = [cls.unk_token] + list(unique_set)

        # 保存词表到文件
        with open(vocab_file, 'w', encoding='utf-8') as f:
            for word in vocab_list:
                f.write(word + '\n')

    @classmethod
    def from_vocab(cls, vocab_file):
        """
        从文件加载词表

        :param vocab_file: 词表文件路径
        :return: JiebaTokenizer实例
        """
        with open(vocab_file, 'r', encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]

        return cls(vocab_list)

    def encode(self, sentence):
        """
        句子编码为索引列表

        :param sentence: 输入句子
        :return: 索引列表
        """
        tokens = self.tokenize(sentence)
        # token转换为索引，未知词用unk索引替代
        return [self.word2index.get(token, self.unk_token_index) for token in tokens]