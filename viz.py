import os
import glob
import sys
import time
import pandas as pd
import torch
import numpy as np
from torch.utils.data import DataLoader
from rdkit import Chem
from utils import build_dataset
from utils.MY_GNN import collate_molgraphs, set_random_seed, MGA, run_an_eval_epoch_heterogeneous_return_weight_py2

start = time.time()


vis_output_dir = 'Vis_Result'
os.makedirs(vis_output_dir, exist_ok=True)
os.makedirs('model', exist_ok=True)

args = {}
args['device'] = "cuda" if torch.cuda.is_available() else "cpu"
args['atom_data_field'] = 'atom'
args['bond_data_field'] = 'etype'
args['classification_metric_name'] = 'roc_auc'
args['regression_metric_name'] = 'r2'

args['in_feats'] = 40
args['rgcn_hidden_feats'] = [256, 256]
args['classifier_hidden_feats'] = 256
args['rgcn_drop_out'] = 0.2
args['drop_out'] = 0.2
args['loop'] = True
args['batch_size'] = 256 

args['task_name'] = 'MT' 

args['select_task_list'] = ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']
args['all_task_list'] = ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']
args['select_task_index'] = []
args['classification_num'] = 0
args['regression_num'] = 0

for index, task in enumerate(args['all_task_list']):
    if task in args['select_task_list']:
        args['select_task_index'].append(index)
for task in args['select_task_list']:
    if task in []:
        args['classification_num'] += 1
    if task in ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']:
        args['regression_num'] += 1

print(f"[*] 模型定义 - 分类任务: {args['classification_num']}个, 回归任务: {args['regression_num']}个")


global_fg_patterns = {}
csv_path = "FragmentDescriptors.csv"  
if os.path.exists(csv_path):
    with open(csv_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'): continue
            parts = line.split('\t')
            if len(parts) >= 3:
                code, desc, smarts = parts[0].strip(), parts[1].strip('"'), parts[2].strip()
                pat = Chem.MolFromSmarts(smarts)
                if pat:
                    global_fg_patterns[f"{desc} ({code})"] = pat
    print(f"✅ 全局初始化：成功从 {csv_path} 加载了 {len(global_fg_patterns)} 种 RDKit 官方标准官能团！")
else:
    print(f"❌ 找不到 {csv_path} 文件！请确保它放在项目根目录下。")
    sys.exit()
data_folder = 'data/'
group_files = glob.glob(os.path.join(data_folder, 'partation0325_group.csv'))

if len(group_files) == 0:
    print("❌ 错误：在 resplit/ 文件夹下没有找到名称包含 'fold10' 的 _group.csv 文件！请检查你的文件名。")
    sys.exit()

group_path = group_files[0]
data_name = os.path.basename(group_path).replace('_group.csv', '')
bin_path = os.path.join(data_folder, f"{data_name}.bin")

current_model_id = f"{args['task_name']}"
model_pth_path = f"model/{current_model_id}_early_stop.pth"

print('\n' + '='*80)
print(f'🎯 锁定待可视化的数据集: {data_name}')
print(f'📂 准备加载的权重文件: {model_pth_path}')
print('='*80 + '\n')


set_random_seed(2026)

train_set, val_set, test_set, task_number = build_dataset.load_graph_from_csv_bin_for_splited(
    bin_path=bin_path,
    group_path=group_path,
    select_task_index=args['select_task_index']
)


eval_model = MGA(in_feats=args['in_feats'], rgcn_hidden_feats=args['rgcn_hidden_feats'],
                 n_tasks=task_number, rgcn_drop_out=args['rgcn_drop_out'],
                 classifier_hidden_feats=args['classifier_hidden_feats'], dropout=args['drop_out'],
                 loop=args['loop'], return_weight=True)


checkpoint = torch.load(model_pth_path, map_location=args['device']) 
if 'model_state_dict' in checkpoint:
    eval_model.load_state_dict(checkpoint['model_state_dict'])        
else:
    eval_model.load_state_dict(checkpoint)                              

eval_model.to(args['device']) 
eval_model.eval()             


train_loader = DataLoader(dataset=train_set, batch_size=args['batch_size'], shuffle=False, collate_fn=collate_molgraphs)
val_loader = DataLoader(dataset=val_set, batch_size=args['batch_size'], shuffle=False, collate_fn=collate_molgraphs)
test_loader = DataLoader(dataset=test_set, batch_size=args['batch_size'], shuffle=False, collate_fn=collate_molgraphs)

data_loaders_to_run = {
    #'Train': train_loader,
    #'Val': val_loader,
    'Test': test_loader
}

for split, current_loader in data_loaders_to_run.items():
    print(f"\n{'='*60}")
    print(f"🌟 正在火力全开处理数据集: 【{split} 集】")
    print(f"{'='*60}")
    
    run_an_eval_epoch_heterogeneous_return_weight_py2(
        args=args, 
        model=eval_model, 
        data_loader=current_loader, 
        fg_patterns=global_fg_patterns, # 🌟 核心：将全局加载好的字典传入
        vis_tasks=['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF'], 
        split_name=split 
    )


elapsed = (time.time() - start)
m, s = divmod(elapsed, 60)
h, m = divmod(m, 60)
print("\n" + "#"*80)
total_processed = len(train_set) + len(val_set) + len(test_set)
print(f"🎉 任务圆满结束！共处理了 {total_processed} 个分子 (含Train/Val/Test)。")
print("总计耗时: {:02d}:{:02d}:{:02d}".format(int(h), int(m), int(s)))
print(f"所有热力图结果已严格按照终点分类，保存在根目录下的 {vis_output_dir}/ 文件夹中！")
print("#"*80)