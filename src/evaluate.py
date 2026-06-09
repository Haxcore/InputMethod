"""
模型评估
    评估模型效果，评估指标为Top-1和Top-5准确率
"""
import torch
from tqdm import tqdm

import config
from tokenizer import JiebaTokenizer
from model import InputMethodModel
from dataset import get_dataloader
from predict import predict_batch

def evaluate(model, dataloader, device):
    """
    评估模型

    :param model: 输入法模型
    :param dataloader: 数据加载器
    :param device: 设备
    :return: (top1_acc, top5_acc)
    """
    total_count = 0
    top1_correct = 0
    top5_correct = 0

    model.eval()
    for inputs, targets in tqdm(dataloader, desc='评估'):
        inputs = inputs.to(device)
        targets = targets.tolist()
        # 获取 top-5 预测结果
        predict_ids = predict_batch(inputs, model)
        # 统计 top-1 和 top-5 的准确率
        for predict, target in zip(predict_ids, targets):
            if predict[0] == target:
                top1_correct += 1
            if target in predict:
                top5_correct += 1
            total_count += 1

    top1_acc = top1_correct / total_count
    top5_acc = top5_correct / total_count

    return top1_acc, top5_acc

def run_evaluate():
    """
    执行评估流程
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = JiebaTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'vocab.txt')
    model = InputMethodModel(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt'))
    dataloader = get_dataloader(train=False)

    # 执行评估
    top1_acc, top5_acc = evaluate(model, dataloader, device)
    # 输出评估结果
    print('============= 评估结果 =============')
    print(f'Top-1 准确率：{top1_acc:.4f}')
    print(f'Top-5 准确率：{top5_acc:.4f}')
    print('===================================')

if __name__ == '__main__':
    run_evaluate()