"""
自定义数据集
    加载JSONL文件并生成张量
"""
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd

import config

class InputMethodDataset(Dataset):

    def __init__(self, file_path):
        """
        初始化数据集

        :param file_path: JSONL文件路径
        """
        self.data = pd.read_json(file_path, lines=True).to_dict('records')

    def __len__(self):
        """
        获取数据集样本数量

        :return: 样本数量
        """
        return len(self.data)

    def __getitem__(self, index):
        """
        获取指定索引的数据样本

        :param index: 数据索引
        :return: (input_tensor, target_tensor)
        """
        input_tensor = torch.tensor(self.data[index]['input'], dtype=torch.long)
        target_tensor = torch.tensor(self.data[index]['target'], dtype=torch.long)

        return input_tensor, target_tensor

def get_dataloader(train=True):
    """
    获取数据加载器

    :param train: 是否加载训练集(True/False，加载训练/测试集)
    :return: DataLoader对象
    """
    file_name = 'train.jsonl' if train else 'test.jsonl'
    dataset = InputMethodDataset(config.PROCESSED_DATA_DIR / file_name)

    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)

if __name__ == '__main__':
    dataloader = get_dataloader()
    for input_tensor, target_tensor in dataloader:
        print(input_tensor.shape, target_tensor.shape)    # torch.Size([64, 5]) torch.Size([64])
        break