import sys
import numpy as np
from utils import build_dataset
import torch
from torch.utils.data import DataLoader
from utils.MY_GNN import collate_molgraphs, EarlyStopping, run_an_eval_predmerge, set_random_seed, MGA
import os
import time
import pandas as pd

start = time.time()

# 1. 基础参数设置
args = {}
args['device'] = "cuda" if torch.cuda.is_available() else "cpu"
args['atom_data_field'] = 'atom'
args['bond_data_field'] = 'etype'
args['classification_metric_name'] = 'roc_auc'
args['regression_metric_name'] = 'r2'
args['batch_size'] = 256
args['mode'] = 'higher'
args['in_feats'] = 40
args['rgcn_hidden_feats'] = [256, 256]
args['classifier_hidden_feats'] = 256
args['rgcn_drop_out'] = 0.2
args['drop_out'] = 0.2
args['loop'] = True

# 2. 任务与数据名称定义
args['task_name'] = 'MT'  # 对应你之前保存的预训练模型名称 (用于加载 .pth)
args['data_name'] = 'application'  # 你要预测的 bin 和 csv 文件前缀

# 3. 动态配置任务列表 (在此处修改任务，下面所有代码会自动适应)
args['all_task_list'] = ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']
args['select_task_list'] = args['all_task_list'] # 预测时通常全选
args['select_task_index'] = list(range(len(args['all_task_list'])))

# 自动计算分类和回归任务数 (预测脚本中主要用于占位，实际预测按全量输出)
args['classification_num'] = 0
args['regression_num'] = len(args['all_task_list']) 
args['task_class'] = 'regression'

args['bin_path'] = 'data/' + args['data_name'] + '.bin'
args['group_path'] = 'data/' + args['data_name'] + '_group.csv'

# 检查结果文件夹是否存在
if not os.path.exists('application'):
    os.makedirs('application')

set_random_seed(666)

print('***************************************************************************************************')
print(f"Start Prediction for task: {args['task_name']} on data: {args['data_name']}")
print('***************************************************************************************************')

# 4. 加载数据
train_set, val_set, test_set, task_number = build_dataset.load_graph_from_csv_bin_for_splited(
    bin_path=args['bin_path'],
    group_path=args['group_path'],
    select_task_index=args['select_task_index']
)
print("Molecule graph generation is complete !")

# 预测时不需 shuffle
train_loader = DataLoader(dataset=train_set, batch_size=args['batch_size'], shuffle=False, collate_fn=collate_molgraphs)
val_loader = DataLoader(dataset=val_set, batch_size=args['batch_size'], shuffle=False, collate_fn=collate_molgraphs)
test_loader = DataLoader(dataset=test_set, batch_size=args['batch_size'], shuffle=False, collate_fn=collate_molgraphs)

# 5. 初始化模型 (关键修改: n_tasks 变为动态获取)
# 这里优先使用数据集返回的 task_number，如果数据集未返回有效值，则使用 list 长度
dynamic_n_tasks = task_number if task_number else len(args['all_task_list'])

model = MGA(in_feats=args['in_feats'], 
            rgcn_hidden_feats=args['rgcn_hidden_feats'],
            n_tasks=dynamic_n_tasks,  # <--- 动态适配任务数，不再写死 9
            rgcn_drop_out=args['rgcn_drop_out'],
            classifier_hidden_feats=args['classifier_hidden_feats'], 
            dropout=args['drop_out'],
            loop=args['loop'], 
            return_weight=True)

model.to(args['device'])

# 6. 加载预训练模型权重
stopper = EarlyStopping(task_name=args['task_name'], mode=args['mode'])
stopper.load_checkpoint(model)
print("Model weights loaded successfully!")

# 7. 执行预测并导出结果
print("Predicting and saving results...")
run_an_eval_predmerge(args, model, val_loader, output_path='application/' + args['task_name'] + '_val_predict.csv')
run_an_eval_predmerge(args, model, train_loader, output_path='application/' + args['task_name'] + '_train_predict.csv')
run_an_eval_predmerge(args, model, test_loader, output_path='application/' + args['task_name'] + '_test_predict.csv')

print("Prediction finished! Check the 'jieguo' folder.")

elapsed = (time.time() - start)
m, s = divmod(elapsed, 60)
h, m = divmod(m, 60)
print("Time used:", "{:d}:{:d}:{:d}".format(int(h), int(m), int(s)))