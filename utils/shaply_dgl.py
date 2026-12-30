import numpy as np
import torch
import dgl
import copy
from itertools import combinations
from scipy.special import comb

def prepare_single_coalition(coalition: list, local_region: list, num_nodes: int):
    """
    计算单个联盟（子结构）的 Shapley 组合及其对应严格权重。
    """
    set_exclude_masks = []
    set_include_masks = []
    set_coeffs = []
    
    # 找出局部区域内的邻居节点
    nodes_around = [node for node in local_region if node not in coalition]
    num_nodes_around = len(nodes_around)
    
    # 博弈总玩家数 p = 邻居数 + 1 (coalition 自身算作一个玩家)
    p = num_nodes_around + 1

    # 枚举邻居的每一种活跃状态组合（Subset 代表当前可见的邻居）
    for subset_len in range(0, num_nodes_around + 1):
        # 计算当前子集（包含 coalition）的总玩家数 S
        S = subset_len + 1  
        
        # 严格的 Shapley 权重公式系数
        # coeff = 1 / (p * C(p-1, S-1)) = 1 / (C(p, S) * (p - S + 1))
        coeff = 1.0 / (comb(p, S) * (p - S + 1))
        
        node_subsets = combinations(nodes_around, subset_len)
        for node_subset in node_subsets:
            # 基础掩码：局部区域以外的节点默认全部保持可见（1.0）作为背景
            base_mask = np.ones(num_nodes)
            base_mask[local_region] = 0.0 # 局部区域先清空
            
            # 将当前组合中活跃的邻居节点恢复为 1.0
            if node_subset:
                base_mask[list(node_subset)] = 1.0
            
            # 排除当前 coalition 的掩码
            set_exclude_mask = base_mask.copy()
            
            # 包含当前 coalition 的掩码
            set_include_mask = base_mask.copy()
            set_include_mask[coalition] = 1.0
            
            set_exclude_masks.append(set_exclude_mask)
            set_include_masks.append(set_include_mask)
            set_coeffs.append(coeff)

    return set_exclude_masks, set_include_masks, set_coeffs


def batch_evaluate_masks(model, bg, masks, args, task_idx, batch_size=256):
    """
    DGL 并行预测
    """
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(masks), batch_size):
            batch_masks = masks[i : i+batch_size]
            current_batch_size = len(batch_masks)
            
            batched_bg = dgl.batch([bg] * current_batch_size).to(args['device'])
            flat_mask = torch.tensor(np.concatenate(batch_masks), dtype=torch.float32, device=args['device']).unsqueeze(1)
            
            original_atom_feats = batched_bg.ndata[args['atom_data_field']].float()
            zero_filled_atom_feats = original_atom_feats * flat_mask
            
            u, v = batched_bg.edges()
            edge_mask = (flat_mask[u] == 1) & (flat_mask[v] == 1)
            
            original_bond_feats = batched_bg.edata[args['bond_data_field']].long()
            zero_filled_bond_feats = original_bond_feats * edge_mask.long().squeeze(-1) 

            logits = model(batched_bg, zero_filled_atom_feats, zero_filled_bond_feats, norm=None)
            
            if isinstance(logits, tuple):
                logits = logits[0]

            if task_idx < args.get('classification_num', 0):
                pred = torch.sigmoid(logits[:, task_idx])
            else:
                pred = logits[:, task_idx]

            preds.extend(pred.cpu().numpy().tolist())

    return np.array(preds)


def l_shapley_parallel_dgl(model, coalitions, bg, args, task_idx, L=3):
    """
    计算多个特定子结构联盟的 Shapley 值
    """
    nx_g = dgl.to_networkx(bg.cpu()).to_undirected()
    num_nodes = bg.num_nodes()

    set_exclude_masks = []
    set_include_masks = []
    set_coeffs = []
    coalition_batch = []

    for coalition in coalitions:
        local_region = copy.copy(coalition)
        for _ in range(L - 1):
            k_neiborhoood = []
            for node in local_region:
                k_neiborhoood += list(nx_g.neighbors(node))
            local_region += k_neiborhoood
            local_region = list(set(local_region))

        single_exclude_mask, single_include_mask, single_coeffs = prepare_single_coalition(coalition, local_region, num_nodes)
        
        set_exclude_masks += single_exclude_mask
        set_include_masks += single_include_mask
        set_coeffs += single_coeffs
        coalition_batch.append(len(single_coeffs))

    exclude_preds = batch_evaluate_masks(model, bg, set_exclude_masks, args, task_idx, batch_size=256)
    include_preds = batch_evaluate_masks(model, bg, set_include_masks, args, task_idx, batch_size=256)

    marginal_contributions = include_preds - exclude_preds
    coeffs = np.array(set_coeffs)

    # 边际贡献 * 严格的权重
    weighted_contributions = marginal_contributions * coeffs
    
    l_shapley_values = []
    start = 0
    for c_batch in coalition_batch:
        l_shapley_values.append(weighted_contributions[start:start+c_batch].sum().item())
        start += c_batch

    return l_shapley_values


def calc_subgraphs_shapley_dgl(model, single_bg, subgraphs: list, args, task_idx, L=3):
    """
    顶层接口：输入评估的多个子结构，输出按贡献值排好序的字典。
    """
    l_shapley_values = l_shapley_parallel_dgl(model, subgraphs, single_bg, args, task_idx, L)

    assert len(subgraphs) == len(l_shapley_values)

    results = dict()
    for i in range(len(subgraphs)):
        results[tuple(subgraphs[i])] = l_shapley_values[i]

    # 根据对平均每个原子的贡献大小进行倒序排序
    results = dict(sorted(results.items(), key=lambda item: item[1]/len(item[0]), reverse=True))

    return results