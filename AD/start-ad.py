# -*- coding: utf-8 -*-
import os
import math
import random
import pandas as pd
import numpy as np

# 使用显式的模块路径导入
from metAppDomain_ADM import NSG


def expWt(x, a=1, eps=0.01):
    return np.exp(-a * (1 - x) / (x + eps))


def clean_and_extract_train_data_by_exact_name(df, smiles_col, task_col):
    """仅用于提取和整理背景训练集数据"""
    from rdkit import Chem
    df = df.copy()
    df.columns = [str(col).strip().upper() for col in df.columns]
    t_smi, t_task = str(smiles_col).strip().upper(), str(task_col).strip().upper()
    if t_smi not in df.columns or t_task not in df.columns:
        return pd.DataFrame()
    df_sub = df[[t_smi, t_task]].copy()
    df_sub.columns = ['smiles', 'exp']
    df_sub['exp_str'] = df_sub['exp'].astype(str)
    df_sub = df_sub[~df_sub['exp_str'].str.contains('123456')]
    df_sub['exp'] = pd.to_numeric(df_sub['exp'], errors='coerce')
    df_sub = df_sub.dropna(subset=['exp'])
    df_sub['smiles'] = df_sub['smiles'].astype(str).str.strip()
    df_sub = df_sub[df_sub['smiles'] != '']
    df_sub['is_valid'] = df_sub['smiles'].apply(
        lambda x: Chem.MolFromSmiles(x) is not None if x else False
    )
    df_sub = df_sub[df_sub['is_valid']].drop_duplicates(subset=['smiles']).sort_values(by='smiles')
    return df_sub[['smiles', 'exp']].reset_index(drop=True)


def select_test_files(initial_dir=None):
    """弹出系统文件选择框，支持多选测试集 CSV 文件"""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)  # 窗口置顶，避免被遮挡
    file_paths = filedialog.askopenfilenames(
        title="请选择要进行应用域 (AD) 评估的测试集 CSV 文件（可多选）",
        initialdir=initial_dir if (initial_dir and os.path.isdir(initial_dir)) else os.getcwd(),
        filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")]
    )
    root.destroy()
    return list(file_paths)


def run_ad_one_click(predicated_dir=None, application_dir=None, test_file_paths=None):
    random.seed(2026)
    np.random.seed(2026)
    os.environ['PYTHONHASHSEED'] = '0'
    BATCH_SIZE = 1000

    # 自动定位上级目录的 predicted 和 application
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)

    if predicated_dir is None:
        predicated_dir = os.path.join(parent_dir, "predicted")
    if application_dir is None:
        application_dir = os.path.join(parent_dir, "application")

    # 1. 检查目录
    if not os.path.isdir(predicated_dir):
        print(f"❌ 找不到训练集目录: {predicated_dir}")
        return
    if not os.path.isdir(application_dir):
        print(f"❌ 找不到参数目录: {application_dir}")
        return

    # 2. 选择测试集文件（未传入时弹窗选择）
    if test_file_paths is None:
        test_file_paths = select_test_files(initial_dir=predicated_dir)
    elif isinstance(test_file_paths, str):
        test_file_paths = [test_file_paths]

    test_file_paths = [p for p in test_file_paths if os.path.isfile(p)]
    if not test_file_paths:
        print("⚠️ 未选择任何有效的测试集 CSV 文件，已取消运行。")
        return

    # 3. 从 application 读取包含 TASK 列的参数 CSV
    app_csvs = sorted([f for f in os.listdir(application_dir) if f.lower().endswith('.csv')])
    if not app_csvs:
        print(f"❌ {application_dir} 目录下没有找到 CSV 参数文件")
        return

    path_ad_params = None
    df_params_raw = None
    candidate_files = sorted(
        app_csvs,
        key=lambda f: (0 if 'ultimate_gridscan' in f.lower() else 1, f)
    )
    for f in candidate_files:
        p = os.path.join(application_dir, f)
        df_tmp = pd.read_csv(p)
        cols_upper = [str(col).strip().upper() for col in df_tmp.columns]
        if 'TASK' in cols_upper:
            path_ad_params = p
            df_params_raw = df_tmp
            df_params_raw.columns = cols_upper
            break

    if df_params_raw is None:
        print(f"❌ {application_dir} 目录下的 CSV 均不包含 'TASK' 列！现有文件及列名如下：")
        for f in app_csvs:
            cols = pd.read_csv(os.path.join(application_dir, f), nrows=0).columns.tolist()
            print(f"   - {f}: {cols}")
        return

    print(f"📄 已读取参数表: {path_ad_params}")
    if 'MODEL_TYPE' in df_params_raw.columns:
        df_params_all = df_params_raw[df_params_raw['MODEL_TYPE'].astype(str).str.strip() == 'yueshu01']
    else:
        df_params_all = df_params_raw

    # 4. 从 predicted 读取 train/val CSV
    all_pred_csvs = sorted([
        f for f in os.listdir(predicated_dir)
        if f.lower().endswith('.csv') and '_with_ad_flags' not in f.lower()
    ])
    train_files = [f for f in all_pred_csvs if 'train' in f.lower() or 'val' in f.lower()]

    if not train_files:
        print(f"❌ {predicated_dir} 目录下没有找到 train/val CSV 文件")
        return

    print(f"📂 训练集文件 ({len(train_files)}): {train_files}")
    print(f"📂 已选测试集 ({len(test_file_paths)}): {test_file_paths}")

    df_train_raw = pd.concat(
        [pd.read_csv(os.path.join(predicated_dir, f)) for f in train_files],
        ignore_index=True
    )
    df_train_raw.columns = [str(col).strip().upper() for col in df_train_raw.columns]
    train_smi_col = next(
        (col for col in df_train_raw.columns if 'SIMI' in col or 'SMILE' in col),
        df_train_raw.columns[0]
    )

    task_to_col_mapping = {
        'KOW': 'True_KOW', 'VP': 'True_VP', 'SW': 'True_SW',
        'HL': 'True_HL', 'KOA': 'True_KOA', 'KOC': 'True_KOC',
        'BAF': 'True_BAF', 'BCF': 'True_BCF', 'BMF': 'True_BMF'
    }
    mt_tasks = ['KOW', 'VP', 'SW', 'HL', 'KOA', 'KOC', 'BAF', 'BCF', 'BMF']

    # 5. 预先构建 9 个终点的 NSG 空间
    nsg_cache = {}
    for task in mt_tasks:
        df_task_match = df_params_all[
            df_params_all['TASK'].astype(str).str.strip().str.upper() == task.upper()
        ]
        if df_task_match.empty:
            nsg_cache[task] = ('No_Params', None, None, None, None, 0)
            continue

        row = df_task_match.iloc[0]
        a = float(row.get('BEST_A', row.get('A', 1.0)))
        eps = float(row.get('BEST_EPS', row.get('EPS', 0.01)))
        rho = float(row['GRID_RHO'])
        weight = float(row['GRID_WEIGHT'])
        actual_train_col = task_to_col_mapping.get(task)

        df_train_clean = clean_and_extract_train_data_by_exact_name(
            df_train_raw, train_smi_col, actual_train_col
        )
        if df_train_clean.empty or len(df_train_clean) < 5:
            nsg_cache[task] = ('No_Data', None, None, None, None, 0)
            continue

        try:
            nsg = NSG(df_train_clean, yCol='exp', smiCol='smiles')
            nsg.calcPairwiseSimilarityWithFp('MACCS_keys')
            kw_opt = {'a': a, 'eps': eps}
            nsg_cache[task] = ('OK', nsg, kw_opt, rho, weight, len(df_train_clean))
        except Exception as e:
            print(f"❌ [{task}] 构建基础应用域空间失败: {e}")
            nsg_cache[task] = ('Error_Debug', None, None, None, None, 0)

    # 6. 对每个选中的测试集文件执行评估并输出结果
    for test_path in test_file_paths:
        test_file = os.path.basename(test_path)
        df_pred = pd.read_csv(test_path)
        orig_smi_col = next(
            (col for col in df_pred.columns if 'smile' in str(col).lower()),
            df_pred.columns[0]
        )
        total_pred = len(df_pred)
        summary_report = []

        for task in mt_tasks:
            status, nsg, kw_opt, rho, weight, n_train = nsg_cache[task]
            if status != 'OK':
                df_pred[f'{task}_In_AD'] = status
                continue

            task_flags = []
            for b_idx in range(math.ceil(total_pred / BATCH_SIZE)):
                chunk = df_pred.iloc[b_idx * BATCH_SIZE : min((b_idx + 1) * BATCH_SIZE, total_pred)].copy()
                chunk = chunk.reset_index(drop=True)
                try:
                    dfQTSM = nsg.genQTSM(chunk, orig_smi_col).fillna(0.0)
                    ad_metrics = nsg.queryADMetrics(
                        dfQTSM, wtFunc1=expWt, kw1=kw_opt,
                        wtFunc2=expWt, kw2=kw_opt, code='|exp'
                    )
                    mask = (
                        (pd.to_numeric(ad_metrics['simiDensity|exp'], errors='coerce').fillna(0.0) >= rho) &
                        (pd.to_numeric(ad_metrics['simiWtLD_w|exp'], errors='coerce').fillna(999.0) <= weight)
                    )
                    task_flags.extend(mask.map({True: 'YES', False: 'NO'}).tolist())
                except Exception as e:
                    print(f"❌ [{test_file} - {task}] 第 {b_idx + 1} 批次计算崩溃: {e}")
                    task_flags.extend(['Error_Debug'] * len(chunk))

            df_pred[f'{task}_In_AD'] = task_flags
            pass_count = task_flags.count('YES')
            pass_rate = (pass_count / total_pred) * 100 if total_pred > 0 else 0
            summary_report.append({
                '任务 (Task)': task,
                '基准域分子数': n_train,
                '通过数 (YES)': pass_count,
                '域内占比': f"{pass_rate:.1f}%"
            })

        print(f"\n[ 🎯 {test_file} - 9大环境终点专属应用域审查看板 ]")
        if summary_report:
            print(pd.DataFrame(summary_report).to_string(index=False))

        out_path = os.path.splitext(test_path)[0] + '_with_AD_Flags-9Tasks.csv'
        df_pred.to_csv(out_path, index=False)
        print(f"🎉 已保存至: {out_path}")


if __name__ == '__main__':
    run_ad_one_click()
