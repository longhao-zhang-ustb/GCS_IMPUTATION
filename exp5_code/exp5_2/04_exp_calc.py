import pandas as pd
from sklearn.metrics import cohen_kappa_score, mean_absolute_error
import numpy as np
from tqdm import tqdm
from scipy.stats import binomtest

def bootstrap_ci(y_true, y_pred, n_bootstraps=1000, metrics='kappa', alpha=0.05):
    np.random.seed(42)
    n = len(y_true)
    metrics_list = []
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    for _ in tqdm(range(n_bootstraps), desc=f"计算 {metrics} 的 95% CI", unit="次"):
        # 有放回地随机抽样
        indices = np.random.choice(n, n, replace=True)
        y_true_sample = y_true[indices]
        y_pred_sample = y_pred[indices]
        # 计算该次抽样的 QWK
        if metrics == 'kappa':
            k = cohen_kappa_score(y_true_sample, y_pred_sample, weights='quadratic')
        elif metrics == 'mae':
            k = mean_absolute_error(y_true_sample, y_pred_sample)
        elif metrics == 'same':
            k = sum(1 for a, b in zip(y_true_sample, y_pred_sample) if a == b) / len(y_true_sample)
        metrics_list.append(k)
        
    # 取 2.5% 和 97.5% 的分位数作为 CI
    lower = np.percentile(metrics_list, (alpha / 2) * 100)
    upper = np.percentile(metrics_list, (1 - alpha / 2) * 100)
    return lower, upper

def compare_methods(y_true, y_pred1, y_pred2):
    """
    比较两种方法完全一致率的差异
    使用McNemar精确检验
    """

    y_true = np.asarray(y_true)
    y_pred1 = np.asarray(y_pred1)
    y_pred2 = np.asarray(y_pred2)

    correct1 = (y_true == y_pred1)
    correct2 = (y_true == y_pred2)

    # 方法1正确、方法2错误
    b = np.sum(correct1 & ~correct2)

    # 方法1错误、方法2正确
    c = np.sum(~correct1 & correct2)

    if b + c == 0:
        return 1.0

    p_value = binomtest(
        int(b),
        int(b + c),
        p=0.5,
        alternative='two-sided'
    ).pvalue

    return p_value

if __name__ == '__main__':
    folds = [0, 1, 2, 3, 4]
    same_list = []
    kappa_list = []
    mae_list = []
    y_true_all = []
    y_pred_all_rutledge_round = []
    y_pred_all_rutledge_ceil = []
    y_pred_all_rutledge_floor = []
    y_pred_all_paul = []
    y_pred_all_meredith_round = []
    y_pred_all_meredith_ceil = []
    y_pred_all_meredith_floor = []
    y_pred_all_similar = []
    
    for fold in folds:
        
        base_file = r'exp5_code\\exp5_2_data\\20261116_dt_record_step6_control_eval_fold' + str(fold) + '_pm_impute.csv'
        similar_file = r'exp5_code\\exp5_2_data\\20261116_dt_record_step6_control_eval_fold' + str(fold) + '_ps_impute.csv'
       
        df_eval = pd.read_csv(base_file)
        df_similar = pd.read_csv(similar_file)
        # 读取真实标签列
        true_labels = df_eval['gcs_verbal'].values.tolist()
        y_true_all.extend(true_labels)
        # rutledge_round
        rutledge_round = df_eval['verbal_rutledge_round'].values.tolist()
        y_pred_all_rutledge_round.extend(rutledge_round)
        # rutledge_ceil
        rutledge_ceil = df_eval['verbal_rutledge_ceil'].values.tolist()
        y_pred_all_rutledge_ceil.extend(rutledge_ceil)
        # rutledge_floor
        rutledge_floor = df_eval['verbal_rutledge_floor'].values.tolist()
        y_pred_all_rutledge_floor.extend(rutledge_floor)
        # paul
        paul = df_eval['verbal_paul'].values.tolist()
        y_pred_all_paul.extend(paul)
        # meredith
        meredith = df_eval['verbal_meredith_round'].values.tolist()
        y_pred_all_meredith_round.extend(meredith)
        # meredith_ceil
        meredith_ceil = df_eval['verbal_meredith_ceil'].values.tolist()
        y_pred_all_meredith_ceil.extend(meredith_ceil)
        # meredith_floor
        meredith_floor = df_eval['verbal_meredith_floor'].values.tolist()
        y_pred_all_meredith_floor.extend(meredith_floor)
        # similar    
        similar = df_similar['verbal_similar'].values.tolist()
        y_pred_all_similar.extend(similar)
        
        true_labels = np.array(true_labels, dtype=int)
        rutledge_round = np.array(rutledge_round, dtype=int)
        rutledge_ceil = np.array(rutledge_ceil, dtype=int)
        rutledge_floor = np.array(rutledge_floor, dtype=int)
        paul = np.array(paul, dtype=int)
        meredith = np.array(meredith, dtype=int)
        meredith_ceil = np.array(meredith_ceil, dtype=int)
        meredith_floor = np.array(meredith_floor, dtype=int)
        similar = np.array(similar, dtype=int)
        
        # 计算完全一致率
        same_rutledge_round = sum(1 for a, b in zip(true_labels, rutledge_round) if a == b) / len(true_labels)
        same_rutledge_ceil = sum(1 for a, b in zip(true_labels, rutledge_ceil) if a == b) / len(true_labels)
        same_rutledge_floor = sum(1 for a, b in zip(true_labels, rutledge_floor) if a == b) / len(true_labels)
        same_paul = sum(1 for a, b in zip(true_labels, paul) if a == b) / len(true_labels)
        same_meredith = sum(1 for a, b in zip(true_labels, meredith) if a == b) / len(true_labels)
        same_meredith_ceil = sum(1 for a, b in zip(true_labels, meredith_ceil) if a == b) / len(true_labels)
        same_meredith_floor = sum(1 for a, b in zip(true_labels, meredith_floor) if a == b) / len(true_labels)
        same_similar = sum(1 for a, b in zip(true_labels, similar) if a == b) / len(true_labels)
        same_list.append([same_rutledge_round, same_rutledge_ceil, same_rutledge_floor, same_paul, same_meredith, same_meredith_ceil, same_meredith_floor, same_similar])
        # 计算二次加权Kappa
        kappa_rutledge_round = cohen_kappa_score(true_labels, rutledge_round, weights='quadratic')
        kappa_rutledge_ceil = cohen_kappa_score(true_labels, rutledge_ceil, weights='quadratic')
        kappa_rutledge_floor = cohen_kappa_score(true_labels, rutledge_floor, weights='quadratic')
        kappa_paul = cohen_kappa_score(true_labels, paul, weights='quadratic')
        kappa_meredith = cohen_kappa_score(true_labels, meredith, weights='quadratic')
        kappa_meredith_ceil = cohen_kappa_score(true_labels, meredith_ceil, weights='quadratic')
        kappa_meredith_floor = cohen_kappa_score(true_labels, meredith_floor, weights='quadratic')
        kappa_similar = cohen_kappa_score(true_labels, similar, weights='quadratic')
        kappa_list.append([kappa_rutledge_round, kappa_rutledge_ceil, kappa_rutledge_floor, kappa_paul, kappa_meredith, kappa_meredith_ceil, kappa_meredith_floor, kappa_similar])
        # 平均绝对误差
        mae_rutledge_round = mean_absolute_error(true_labels, rutledge_round)
        mae_rutledge_ceil = mean_absolute_error(true_labels, rutledge_ceil)
        mae_rutledge_floor = mean_absolute_error(true_labels, rutledge_floor)
        mae_paul = mean_absolute_error(true_labels, paul)
        mae_meredith = mean_absolute_error(true_labels, meredith)
        mae_meredith_ceil = mean_absolute_error(true_labels, meredith_ceil)
        mae_meredith_floor = mean_absolute_error(true_labels, meredith_floor)
        mae_similar = mean_absolute_error(true_labels, similar)
        mae_list.append([mae_rutledge_round, mae_rutledge_ceil, mae_rutledge_floor, mae_paul, mae_meredith, mae_meredith_ceil, mae_meredith_floor, mae_similar])
        
    same_list = np.array(same_list)
    kappa_list = np.array(kappa_list)
    mae_list = np.array(mae_list)
    
    methods = {
        'Rutledge_round': np.array(y_pred_all_rutledge_round),
        'Rutledge_ceil': np.array(y_pred_all_rutledge_ceil),
        'Rutledge_floor': np.array(y_pred_all_rutledge_floor),
        'Paul': np.array(y_pred_all_paul),
        'Meredith_round': np.array(y_pred_all_meredith_round),
        'Meredith_ceil': np.array(y_pred_all_meredith_ceil),
        'Meredith_floor': np.array(y_pred_all_meredith_floor),
        'Similar': np.array(y_pred_all_similar)
    }

    y_true = np.array(y_true_all)

    reference_method = 'Rutledge_round'

    results = []

    for method_name, method_pred in methods.items():

        if method_name == reference_method:
            continue

        # 完全一致率
        result_same = compare_methods(
            y_true,
            methods[reference_method],
            method_pred
        )

        results.append({
            'Comparison': f'{reference_method} vs {method_name}',
            'Same_p': result_same
        })
        
    df_results = pd.DataFrame(results)

    print(df_results.to_string(index=False))
    exit()
    
    # same_list的同一列的平均值
    same_list_mean = np.mean(same_list, axis=0)
    # same_list的同一列的标准差
    same_list_std = np.std(same_list, axis=0, ddof=1)
    # 打印均值±标准差
    # print('same_list的同一列的均值±标准差:')
    # for i in range(len(same_list_mean)):
    #     print(f'列{i}: {same_list_mean[i]:.4f} ± {same_list_std[i]:.4f}')
    # 计算完全一致率的95% CI
    same_rutledge_round_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_round, n_bootstraps=1000, metrics = 'same')
    same_rutledge_ceil_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_ceil, n_bootstraps=1000, metrics = 'same')
    same_rutledge_floor_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_floor, n_bootstraps=1000, metrics = 'same')
    same_paul_ci = bootstrap_ci(y_true_all, y_pred_all_paul, n_bootstraps=1000, metrics = 'same')
    same_merededith_round_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_round, n_bootstraps=1000, metrics = 'same')
    same_merededith_ceil_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_ceil, n_bootstraps=1000, metrics = 'same')
    same_merededith_floor_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_floor, n_bootstraps=1000, metrics = 'same')
    same_similar_ci = bootstrap_ci(y_true_all, y_pred_all_similar, n_bootstraps=1000, metrics = 'same')
    print(f'mean±sd: {same_list_mean[1]:.3f} ± {same_list_std[1]:.3f}', f'same_rutledge_ceil_ci的95% CI: ({same_rutledge_ceil_ci[0]:.3f}, {same_rutledge_ceil_ci[1]:.3f})')
    print(f'mean±sd: {same_list_mean[2]:.3f} ± {same_list_std[2]:.3f}', f'same_rutledge_floor_ci的95% CI: ({same_rutledge_floor_ci[0]:.3f}, {same_rutledge_floor_ci[1]:.3f})')
    print(f'mean±sd: {same_list_mean[0]:.3f} ± {same_list_std[0]:.3f}', f'same_rutledge_round_ci的95% CI: ({same_rutledge_round_ci[0]:.3f}, {same_rutledge_round_ci[1]:.3f})')
    print(f'mean±sd: {same_list_mean[5]:.3f} ± {same_list_std[5]:.3f}', f'same_merededith_ceil_ci的95% CI: ({same_merededith_ceil_ci[0]:.3f}, {same_merededith_ceil_ci[1]:.3f})')
    print(f'mean±sd: {same_list_mean[6]:.3f} ± {same_list_std[6]:.3f}', f'same_merededith_floor_ci的95% CI: ({same_merededith_floor_ci[0]:.3f}, {same_merededith_floor_ci[1]:.3f})')
    print(f'mean±sd: {same_list_mean[4]:.3f} ± {same_list_std[4]:.3f}', f'same_merededith_round_ci的95% CI: ({same_merededith_round_ci[0]:.3f}, {same_merededith_round_ci[1]:.3f})')
    print(f'mean±sd: {same_list_mean[3]:.3f} ± {same_list_std[3]:.3f}', f'same_paul_ci的95% CI: ({same_paul_ci[0]:.3f}, {same_paul_ci[1]:.3f})')
    print(f'mean±sd: {same_list_mean[7]:.3f} ± {same_list_std[7]:.3f}', f'same_similar_ci的95% CI: ({same_similar_ci[0]:.3f}, {same_similar_ci[1]:.3f})')
    
    # kappa_list的同一列的平均值
    kappa_list_mean = np.mean(kappa_list, axis=0)
    # kappa_list的同一列的标准差
    kappa_list_std = np.std(kappa_list, axis=0, ddof=1)
    # 打印均值±标准差
    # print('kappa_list的同一列的均值±标准差:')
    # for i in range(len(kappa_list_mean)):
    #     print(f'列{i}: {kappa_list_mean[i]:.4f} ± {kappa_list_std[i]:.4f}')
    # 计算kappa的95% CI
    kappa_rutledge_round_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_round, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    kappa_rutledge_ceil_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_ceil, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    kappa_rutledge_floor_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_floor, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    kappa_paul_ci = bootstrap_ci(y_true_all, y_pred_all_paul, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    kappa_meredith_round_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_round, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    kappa_meredith_ceil_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_ceil, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    kappa_meredith_floor_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_floor, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    kappa_similar_ci = bootstrap_ci(y_true_all, y_pred_all_similar, n_bootstraps=1000, metrics = 'kappa', alpha=0.05)
    # 打印kappa的95% CI
    print(f'{kappa_list_mean[1]:.3f} ± {kappa_list_std[1]:.3f}', f'kappa_rutledge_ceil_ci的95% CI: ({kappa_rutledge_ceil_ci[0]:.3f}, {kappa_rutledge_ceil_ci[1]:.3f})')
    print(f'{kappa_list_mean[2]:.3f} ± {kappa_list_std[2]:.3f}', f'kappa_rutledge_floor_ci的95% CI: ({kappa_rutledge_floor_ci[0]:.3f}, {kappa_rutledge_floor_ci[1]:.3f})')
    print(f'{kappa_list_mean[0]:.3f} ± {kappa_list_std[0]:.3f}', f'kappa_rutledge_round_ci的95% CI: ({kappa_rutledge_round_ci[0]:.3f}, {kappa_rutledge_round_ci[1]:.3f})')
    print(f'{kappa_list_mean[5]:.3f} ± {kappa_list_std[5]:.3f}', f'kappa_meredith_ceil_ci的95% CI: ({kappa_meredith_ceil_ci[0]:.3f}, {kappa_meredith_ceil_ci[1]:.3f})')
    print(f'{kappa_list_mean[6]:.3f} ± {kappa_list_std[6]:.3f}', f'kappa_meredith_floor_ci的95% CI: ({kappa_meredith_floor_ci[0]:.3f}, {kappa_meredith_floor_ci[1]:.3f})')
    print(f'{kappa_list_mean[4]:.3f} ± {kappa_list_std[4]:.3f}', f'kappa_meredith_round_ci的95% CI: ({kappa_meredith_round_ci[0]:.3f}, {kappa_meredith_round_ci[1]:.3f})')
    print(f'{kappa_list_mean[3]:.3f} ± {kappa_list_std[3]:.3f}', f'kappa_paul_ci的95% CI: ({kappa_paul_ci[0]:.3f}, {kappa_paul_ci[1]:.3f})')
    print(f'{kappa_list_mean[7]:.3f} ± {kappa_list_std[7]:.3f}', f'kappa_similar_ci的95% CI: ({kappa_similar_ci[0]:.3f}, {kappa_similar_ci[1]:.3f})')    
        
    # mae_list的同一列的平均值
    mae_list_mean = np.mean(mae_list, axis=0)
    # mae_list的同一列的标准差
    mae_list_std = np.std(mae_list, axis=0, ddof=1)
    # 打印均值±标准差
    # print('mae_list的同一列的均值±标准差:')
    # for i in range(len(mae_list_mean)):
    #     print(f'列{i}: {mae_list_mean[i]:.4f} ± {mae_list_std[i]:.4f}')
    # 计算mae的95% CI
    mae_rutledge_round_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_round, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    mae_rutledge_ceil_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_ceil, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    mae_rutledge_floor_ci = bootstrap_ci(y_true_all, y_pred_all_rutledge_floor, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    mae_paul_ci = bootstrap_ci(y_true_all, y_pred_all_paul, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    mae_meredith_round_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_round, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    mae_meredith_ceil_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_ceil, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    mae_meredith_floor_ci = bootstrap_ci(y_true_all, y_pred_all_meredith_floor, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    mae_similar_ci = bootstrap_ci(y_true_all, y_pred_all_similar, n_bootstraps=1000, metrics = 'mae', alpha=0.05)
    print(f'mean±sd: {mae_list_mean[1]:.3f} ± {mae_list_std[1]:.3f}', f'mae_rutledge_ceil_ci的95% CI: ({mae_rutledge_ceil_ci[0]:.3f}, {mae_rutledge_ceil_ci[1]:.3f})')
    print(f'mean±sd: {mae_list_mean[2]:.3f} ± {mae_list_std[2]:.3f}', f'mae_rutledge_floor_ci的95% CI: ({mae_rutledge_floor_ci[0]:.3f}, {mae_rutledge_floor_ci[1]:.3f})')
    print(f'mean±sd: {mae_list_mean[0]:.3f} ± {mae_list_std[0]:.3f}', f'mae_rutledge_round_ci的95% CI: ({mae_rutledge_round_ci[0]:.3f}, {mae_rutledge_round_ci[1]:.3f})')
    print(f'mean±sd: {mae_list_mean[5]:.3f} ± {mae_list_std[5]:.3f}', f'mae_meredith_ceil_ci的95% CI: ({mae_meredith_ceil_ci[0]:.3f}, {mae_meredith_ceil_ci[1]:.3f})')
    print(f'mean±sd: {mae_list_mean[6]:.3f} ± {mae_list_std[6]:.3f}', f'mae_meredith_floor_ci的95% CI: ({mae_meredith_floor_ci[0]:.3f}, {mae_meredith_floor_ci[1]:.3f})')
    print(f'mean±sd: {mae_list_mean[4]:.3f} ± {mae_list_std[4]:.3f}', f'mae_meredith_round_ci的95% CI: ({mae_meredith_round_ci[0]:.3f}, {mae_meredith_round_ci[1]:.3f})')
    print(f'mean±sd: {mae_list_mean[3]:.3f} ± {mae_list_std[3]:.3f}', f'mae_paul_ci的95% CI: ({mae_paul_ci[0]:.3f}, {mae_paul_ci[1]:.3f})')
    print(f'mean±sd: {mae_list_mean[7]:.3f} ± {mae_list_std[7]:.3f}', f'mae_similar_ci的95% CI: ({mae_similar_ci[0]:.3f}, {mae_similar_ci[1]:.3f})')
