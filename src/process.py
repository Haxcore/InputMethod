"""
数据预处理
    原始数据清洗、分词、编码与划分，生成模型可直接读取的标准格式数据集，保存到jsonl文件中
"""
import jieba
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import config

print(__file__)

def build_dataset(sentences, word2index):
    indexed_sentences = [[word2index.get(token, 0) for token in jieba.cut(sentence)] for sentence in
                               sentences]
    dataset = []
    for sentence in tqdm(indexed_sentences, desc="构建数据集"):
        for i in range(len(sentence) - config.SEQ_LEN):
            input = sentence[i:i + config.SEQ_LEN]
            target = sentence[i + config.SEQ_LEN]
            dataset.append({'input': input, 'target': target})

    return dataset

def process():
    print("开始处理数据")

    # 1.读取文件，随机抽样.sample(frac=0.1)
    df = pd.read_json(config.RAW_DATA_DIR / 'synthesized_.jsonl', lines=True, orient='records')
    print(df.head())

    # 2.提取句子
    sentences = []
    for dialog in df['dialog']:
        for sentence in dialog:
            sentences.append(sentence.split('：')[1])
    print(f'句子总数:{len(sentences)}')

    # 3.划分数据集
    train_sentences, test_sentences = train_test_split(sentences, test_size=0.2)

    # 4.构建词表
    vocab_set = set()
    for sentence in tqdm(train_sentences, desc='构建词表'):
        vocab_set.update(jieba.cut(sentence))
    vocab_list = ['<unk>'] + list(vocab_set)
    print(f'词表大小:{len(vocab_list)}')

    # 5.保存词表
    with open(config.MODELS_DIR / 'vocab.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(vocab_list))

    # 6.构建训练集
    word2index = {word:index for index, word in enumerate(vocab_list)}
    train_dataset = build_dataset(train_sentences, word2index)

    # 7.保存训练集
    pd.DataFrame(train_dataset).to_json(config.PROCESSED_DATA_DIR / 'train.jsonl', lines=True, orient='records')

    # 8.构建测试集
    test_dataset = build_dataset(test_sentences, word2index)

    # 9.保存测试集
    pd.DataFrame(test_dataset).to_json(config.PROCESSED_DATA_DIR / 'test.jsonl', lines=True, orient='records')

    print("数据处理完成")

if __name__ == '__main__':
    process()