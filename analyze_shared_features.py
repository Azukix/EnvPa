import os
import sys
import glob
import torch
import dgl
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from rdkit import Chem
from torch.utils.data import DataLoader

# =======================================================
# 本地模块导入 (请确保 utils 文件夹及相应模块存在)
# =======================================================
from utils import build_dataset
from utils.MY_GNN import collate_molgraphs, set_random_seed, MGA
from utils import weight_visualization2

# =======================================================
# 1. 初始化全局参数 (需与训练时完全一致)
# =======================================================
args = {}
args['device'] = "cuda" if torch.cuda.is_available() else "cpu"
args['atom_data_field'] = 'atom'
args['bond_data_field'] = 'etype'

# 模型结构参数
args['in_feats'] = 40
args['rgcn_hidden_feats'] = [256, 256]
args['classifier_hidden_feats'] = 256
args['rgcn_drop_out'] = 0.2
args['drop_out'] = 0.2
args['loop'] = True

args['select_task_list'] = ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']
args['all_task_list'] = ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']
args['select_task_index'] = [0, 1, 2, 3, 4, 5, 6, 7, 8]
task_number = len(args['select_task_list'])

# 统一创建输出文件夹
os.makedirs('Analysis_Result/tsne', exist_ok=True)
os.makedirs('Analysis_Result/shared_attention', exist_ok=True)
os.makedirs('Analysis_Result/retrieval', exist_ok=True)
os.makedirs('Analysis_Result/substructures', exist_ok=True)


# =======================================================
# 2. 核心特征截获模块
# =======================================================
def extract_shared_info(args, model, data_loader):
    """手动执行前向传播，截获全局共享特征和原子级共享权重"""
    model.eval()
    pooled_shared_feats_list = []
    smiles_list_all = []
    atom_shared_weights_dict = {}

    print("🔍 正在提取整个数据集的共享特征...")
    with torch.no_grad():
        for batch_id, batch_data in enumerate(data_loader):
            smiles, bg, labels, mask = batch_data
            atom_feats = bg.ndata[args['atom_data_field']].float().to(args['device'])
            bond_feats = bg.edata[args['bond_data_field']].long().to(args['device'])
            
            # GNN 层更新
            node_feats = atom_feats
            for gnn in model.gnn_layers:
                node_feats = gnn(bg, node_feats, bond_feats, norm=None)
            
            # 共享特征计算与截获
            with bg.local_scope():
                bg.ndata['h'] = node_feats
                shared_w = model.weighted_sum_readout.shared_weighting(node_feats)
                bg.ndata['w'] = shared_w
                
                shared_feats_sum = dgl.readout.sum_nodes(bg, 'h', 'w')
                pooled_shared_feats_list.append(shared_feats_sum.cpu().numpy())
                
                unbatch_bg = dgl.unbatch(bg)
                for mol_idx, s in enumerate(smiles):
                    atom_shared_weights_dict[s] = unbatch_bg[mol_idx].ndata['w'].cpu()

            smiles_list_all.extend(smiles)

    pooled_shared_feats = np.concatenate(pooled_shared_feats_list, axis=0)
    print(f"✅ 提取完成！共提取 {len(smiles_list_all)} 个分子，共享特征维度: {pooled_shared_feats.shape}")
    return pooled_shared_feats, atom_shared_weights_dict, smiles_list_all


# =======================================================
# 3. 方案一：t-SNE 降维聚类
# =======================================================
def run_analysis_tsne(pooled_shared_feats, smiles_list):
    print("\n🎨 [方案一] 正在运行 t-SNE 降维聚类...")
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    embedded_feats = tsne.fit_transform(pooled_shared_feats)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=embedded_feats[:, 0], y=embedded_feats[:, 1], alpha=0.6, edgecolor=None)
    plt.title('t-SNE Projection of Shared Feature Space', fontsize=14)
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    
    save_path = 'Analysis_Result/tsne/shared_space_tsne.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 图像已保存至: {save_path}")


# =======================================================
# 4. 方案二：特定分子共享注意力热图
# =======================================================
def run_analysis_shared_attention(atom_shared_weights_dict, target_smiles_list):
    print("\n🎨 [方案二] 正在生成指定分子的共享特征注意力热图...")
    for s in target_smiles_list:
        if s in atom_shared_weights_dict:
            weights = atom_shared_weights_dict[s]
            try:
                weight_visualization2.weight_visulize_py2(
                    s, weights, 'Shared_Attention', 
                    is_shapley=False, 
                    save_dir='Analysis_Result/shared_attention'
                )
                print(f"  - 成功生成分子: {s}")
            except Exception as e:
                print(f"  - ⚠️ 生成分子 {s} 失败: {e}")
        else:
            print(f"  - ⚠️ 分子 {s} 不在当前数据集中。")


# =======================================================
# 5. 方案三：特征高激活分子检索
# =======================================================
def run_analysis_feature_retrieval(pooled_shared_feats, smiles_list, top_k=5, num_features=10):
    print(f"\n🔍 [方案三] 正在检索激发模型共同特征最强烈的分子 (前 {num_features} 维)...")
    results = []
    for feat_idx in range(num_features):
        top_k_indices = np.argsort(pooled_shared_feats[:, feat_idx])[::-1][:top_k]
        for rank, idx in enumerate(top_k_indices):
            results.append({
                'Feature_Dimension': f'Dim_{feat_idx}',
                'Rank': rank + 1,
                'SMILES': smiles_list[idx],
                'Activation_Value': float(pooled_shared_feats[idx, feat_idx])
            })
            
    df_retrieval = pd.DataFrame(results)
    save_path = 'Analysis_Result/retrieval/top_activating_molecules.csv'
    df_retrieval.to_csv(save_path, index=False)
    print(f"✅ 检索结果已保存至: {save_path}")


# =======================================================
# 6. 方案四：核心官能团匹配与重要性聚合
# =======================================================
def load_fg_patterns(csv_path="FragmentDescriptors.csv"):
    global_fg_patterns = {}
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
        print(f"✅ [方案四准备] 成功从 {csv_path} 加载 {len(global_fg_patterns)} 种标准官能团！")
    else:
        print(f"❌ 警告：未找到 {csv_path}，请确保其在项目根目录下。方案四将跳过。")
    return global_fg_patterns


def run_analysis_shared_substructures(atom_shared_weights_dict, global_fg_patterns):
    if not global_fg_patterns:
        return
        
    print("\n🔬 [方案四] 正在匹配官能团并聚合共享层注意力权重...")
    fg_stats = {fg_name: {'total_weight': 0.0, 'match_count': 0} for fg_name in global_fg_patterns.keys()}
    
    processed_mols = 0
    for smiles, weights_tensor in atom_shared_weights_dict.items():
        mol = Chem.MolFromSmiles(smiles)
        if not mol: continue
        
        weights_np = weights_tensor.numpy().squeeze() 
        for fg_name, pat in global_fg_patterns.items():
            matches = mol.GetSubstructMatches(pat)
            if not matches: continue
            
            for match_indices in matches:
                fg_weight = np.mean(weights_np[list(match_indices)])
                fg_stats[fg_name]['total_weight'] += fg_weight
                fg_stats[fg_name]['match_count'] += 1
                
        processed_mols += 1
        if processed_mols % 200 == 0:
            print(f"⏳ 官能团匹配进度: 已处理 {processed_mols} 个分子...")

    results = []
    for fg_name, stats in fg_stats.items():
        if stats['match_count'] > 0:
            avg_weight = stats['total_weight'] / stats['match_count']
            results.append({
                'Functional_Group': fg_name,
                'Total_Occurrences': stats['match_count'],
                'Average_Shared_Attention': avg_weight,
                'Total_Shared_Attention': stats['total_weight']
            })
            
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values(by='Average_Shared_Attention', ascending=False)
    
    save_path = 'Analysis_Result/substructures/Shared_Layer_Key_Substructures.csv'
    df_results.to_csv(save_path, index=False, encoding='utf-8-sig')
    
    print(f"\n✅ 官能团共享重要性分析完成！结果已保存至: {save_path}")
    print("🏆 Top 10 最受共享层关注的官能团：")
    print(df_results.head(10).to_string(index=False))


# =======================================================
# 主函数入口
# =======================================================
if __name__ == '__main__':
    set_random_seed(2026)
    
    # --- 🎯 替换为你提供的文件路径 ---
    pretrained_pth = 'model/MT_early_stop.pth'
    bin_path = 'data/partation0325.bin'
    group_path = 'data/partation0325.csv'
    # ----------------------------------
    
    print("=====================================================")
    print("🚀 启动多任务模型共享特征综合分析流水线")
    print("=====================================================")
    print(f"📖 模型权重: {pretrained_pth}")
    print(f"📂 数据集: {group_path}")

    # 1. 加载测试数据集
    train_set, val_set, test_set, task_num = build_dataset.load_graph_from_csv_bin_for_splited(
        bin_path=bin_path,
        group_path=group_path,
        select_task_index=args['select_task_index']
    )
    test_loader = DataLoader(dataset=test_set, batch_size=128, collate_fn=collate_molgraphs)
    
    # 2. 初始化模型并加载已训练好的权重
    model = MGA(in_feats=args['in_feats'], rgcn_hidden_feats=args['rgcn_hidden_feats'],
                n_tasks=task_num, rgcn_drop_out=args['rgcn_drop_out'],
                classifier_hidden_feats=args['classifier_hidden_feats'], dropout=args['drop_out'],
                loop=args['loop'])
    model.to(args['device'])
    
    if os.path.exists(pretrained_pth):
        checkpoint = torch.load(pretrained_pth, map_location=args['device'])
        # 兼容处理：如果你保存的字典键名带有 'model_state_dict'，则按字典取；若直接是权重，则直接加载
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        print("✅ 模型权重加载成功！")
    else:
        print(f"❌ 找不到模型文件: {pretrained_pth}")
        sys.exit()
    
    # 3. 截获核心特征数据
    pooled_shared_feats, atom_shared_weights_dict, smiles_list_all = extract_shared_info(args, model, test_loader)
    
    # 4. 执行所有分析方案
    if len(smiles_list_all) > 0:
        # [方案一]
        run_analysis_tsne(pooled_shared_feats, smiles_list_all)
        
        # [方案二] 默认提取前 3 个分子画图，你可以把这个列表换成你想观察的特定 SMILES
        sample_smiles_to_viz = smiles_list_all[:3]  
        run_analysis_shared_attention(atom_shared_weights_dict, sample_smiles_to_viz)
        
        # [方案三]
        run_analysis_feature_retrieval(pooled_shared_feats, smiles_list_all, top_k=5, num_features=10)
        
        # [方案四] 先加载字典，再进行聚合
        global_fg_patterns = load_fg_patterns("FragmentDescriptors.csv")
        run_analysis_shared_substructures(atom_shared_weights_dict, global_fg_patterns)
        
    print("\n🎉 全部流水线执行完毕！")