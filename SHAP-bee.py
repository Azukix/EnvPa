# -*- coding: utf-8 -*-
"""
官能团 Shapley 统计与官方 SHAP 蜂群图绘制脚本 (集成注意力权重映射)
- Part 1: 遍历 Train, Val, Test 进行多任务 Top 5 促进/抑制官能团统计与汇总落盘
- Part 2: 针对 Train 集绘制官方 shap.summary_plot 蜂群图 (特征值映射为 Mean Attention 权重)
"""

import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

# =========================================================================
# ⚙️ 配置区：输入文件名与目标终点
# =========================================================================
dataset_files = {
    'train': 'All_FunctionalGroups_Shapley_Train.csv',
    'val': 'All_FunctionalGroups_Shapley_Val.csv',
    'test': 'All_FunctionalGroups_Shapley_Test.csv'
}

vis_tasks =  ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']

task_mapping = {

}

def extract_fg_name(col_name):
    """
    提取 fr_ 之后的所有字符：
    例如: 'AAA(fr_Al_COO)' -> 'Al_COO'
          'fr_Ar_N'       -> 'Ar_N'
    """
    col_str = str(col_name)
    if 'fr_' in col_str:
        start_idx = col_str.find('fr_') + 3
        result = col_str[start_idx:]
        if result.endswith(')'):
            result = result[:-1]
        return result.strip()
    return col_str

print("📊 开始分析 RDKit 标准官能团的 Shapley 与注意力贡献度（多任务+多数据集）...\n")

# =========================================================================
# Part 1. 批量统计部分 (循环遍历 Train, Val, Test 三个数据集)
# =========================================================================
for ds_name, file_path in dataset_files.items():
    print(f"\n" + "#"*80)
    print(f"📦 正在处理数据集: {ds_name.upper()} ({file_path})")
    print("#"*80)
    
    if not os.path.exists(file_path):
        print(f"⚠️ 找不到文件 {file_path}，跳过该数据集的统计分析。")
        continue
        
    df = pd.read_csv(file_path)
    available_tasks = [t for t in vis_tasks if t in df['Task'].unique()]
    
    for task in available_tasks:
        print(f"\n🎯 任务预测终点: {task}")
        print(f"{'-'*50}")

        task_df = df[df['Task'] == task]
        if task_df.empty:
            continue

        agg_dict = {
            'Frequency': ('Functional_Group', 'count'),
            'Mean_Shapley': ('Shapley_Value', 'mean')
        }
        if 'Mean_Attention_Value' in task_df.columns:
            agg_dict['Mean_Attention'] = ('Mean_Attention_Value', 'mean')

        summary = task_df.groupby('Functional_Group').agg(**agg_dict).reset_index()
        summary = summary[summary['Frequency'] >= 3]

        pos_top5 = summary[summary['Mean_Shapley'] > 0].sort_values(by='Mean_Shapley', ascending=False).head(5)
        print("🔴 增加/促进该终点数值的【正向官能团 Top 5】 (Shapley > 0):")
        if pos_top5.empty:
            print("   (未找到频次达标的正向官能团)")
        else:
            pos_top5.index = range(1, len(pos_top5) + 1)
            print(pos_top5.to_string())

        neg_top5 = summary[summary['Mean_Shapley'] < 0].sort_values(by='Mean_Shapley', ascending=True).head(5)
        print("\n🔵 降低/抑制该终点数值的【负向官能团 Top 5】 (Shapley < 0):")
        if neg_top5.empty:
            print("   (未找到频次达标的负向官能团)")
        else:
            neg_top5.index = range(1, len(neg_top5) + 1)
            print(neg_top5.to_string())

        out_summary_name = f"Alerts_{ds_name}_{task}_Summary.csv"
        summary.sort_values(by='Mean_Shapley', ascending=False).to_csv(out_summary_name, index=False, encoding='utf-8-sig')
        print(f"\n💾 统计表已保存至: {out_summary_name}")

# =========================================================================
# Part 2. 绘制蜂群图部分 (基于训练集 Train，颜色映射为注意力权重)
# =========================================================================
print(f"\n" + "="*80)
print("🐝 开始为训练集 (Train) 批量生成 SHAP 蜂群图 (Attention 特征映射)...")
print("="*80)

train_file = dataset_files['train']
if not os.path.exists(train_file):
    print(f"❌ 错误: 找不到训练集文件 {train_file}，无法绘制蜂群图！")
else:
    df_train = pd.read_csv(train_file)
    
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.size'] = 25
    plt.rcParams['axes.unicode_minus'] = False
    
    for target_task in vis_tasks:
        if target_task not in df_train['Task'].unique():
            print(f"⚠️ 训练集中未发现终点 [{target_task}] 的数据，跳过绘图。")
            continue
            
        print(f"🎬 正在绘制训练集终点 [{target_task}] 的蜂群图...")
        task_df = df_train[df_train['Task'] == target_task]
        
        # 1. 聚合数据：SHAP 和 Attention 都求均值（同一分子出现多个同类基团时）
        has_attn = 'Mean_Attention_Value' in task_df.columns
        agg_kwargs = {
            'Mean_Shapley': ('Shapley_Value', 'mean'),  # 这里从 sum 改为 mean
            'FG_Count': ('Shapley_Value', 'count')
        }
        if has_attn:
            agg_kwargs['Avg_Attention'] = ('Mean_Attention_Value', 'mean')
            
        agg_df = task_df.groupby(['Parent_SMILES', 'Functional_Group']).agg(**agg_kwargs).reset_index()


        # 2. 数据透视
        shap_matrix = agg_df.pivot(index='Parent_SMILES', columns='Functional_Group', values='Mean_Shapley').fillna(0)
        
        if has_attn:
            feat_matrix = agg_df.pivot(index='Parent_SMILES', columns='Functional_Group', values='Avg_Attention').fillna(0)
        else:
            feat_matrix = agg_df.pivot(index='Parent_SMILES', columns='Functional_Group', values='FG_Count').fillna(0)

        cleaned_columns = [extract_fg_name(col) for col in shap_matrix.columns]
        shap_matrix.columns = cleaned_columns
        feat_matrix.columns = cleaned_columns

        # 3. 筛选展示前 5 个核心官能团
        max_display = min(5, shap_matrix.shape[1])
        if max_display == 0:
            print(f"❌ 终点 [{target_task}] 无有效官能团特征，跳过。")
            continue
            
        mean_abs_shap = shap_matrix.abs().mean().sort_values(ascending=False)
        top_features = mean_abs_shap.head(max_display).index

        shap_matrix_top = shap_matrix[top_features]
        feat_matrix_top = feat_matrix[top_features]

        # 4. 构建画布并调用 shap 官方绘图
        # 注意：shap.summary_plot 内部会自动覆盖 figsize，通过 plot_size 参数控制尺寸更有效
        shap.summary_plot(
            shap_values=shap_matrix_top.values, 
            features=feat_matrix_top,          
            plot_size=(8, 4.5),  # 直接在这里控制画布宽高（单位：英寸）
            show=False
        )

        fig = plt.gcf()
        ax = plt.gca()
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        
        # 1) 放大图上的散点 (将所有 PathCollection 的点大小统一调大，比如 s=60 或 80)
        for col in ax.collections:
            col.set_sizes([60])  # 可根据视觉效果调整为 40 ~ 100

        # 2) 移除 X=0 处的竖线
        for line in list(ax.get_lines()):
            x_data = line.get_xdata()
            if len(x_data) >= 2 and x_data[0] == 0 and x_data[1] == 0:
                line.remove()

        mapped_label = task_mapping.get(target_task, target_task)
        ax.set_xlabel(f"Mean SHAP value (impact on {mapped_label})", fontsize=22, fontname='Times New Roman')


        ax.tick_params(labelsize=20)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontname('Times New Roman')
            label.set_fontsize(20)

        # 3) 正确获取侧边 Colorbar 所在的 Axes (fig.axes[-1] 就是右侧的颜色条)
        # 3) 正确获取侧边 Colorbar 所在的 Axes (fig.axes[-1] 就是右侧的颜色条)
        if len(fig.axes) > 1:
            cbar_ax = fig.axes[-1]
            
            # 👉 关键：把 colorbar 调粗（直接修改宽度）
            pos = cbar_ax.get_position()
            cbar_ax.set_position([pos.x0, pos.y0, 0.025, pos.height])  # 0.025 是宽度，嫌不够粗可以改成 0.03 或 0.035

            # 修改 "Feature value" 标签文本与字号
            cbar_ax.set_ylabel("Attention value", fontname='Times New Roman', fontsize=22, labelpad=10)
            # 修改 "High" 和 "Low" 的字号与字体
            cbar_ax.tick_params(labelsize=20)
            for label in cbar_ax.get_yticklabels():
                label.set_fontname('Times New Roman')
                label.set_fontsize(20)


        out_img_file = f"SHAP_Beeswarm_Train_{target_task}.png"
        plt.savefig(out_img_file, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()



print("\n🎉 所有数据集的统计与训练集蜂群图批量处理完毕！")