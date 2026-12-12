import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import cohen_kappa_score, mean_absolute_error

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

if __name__ == '__main__':
    many_method_file_impute = r'exp5_code\\exp5_3_data\\20261116_dt_record_step6_to_be_filled_pm_impute.csv'
    similar_impute = r'exp5_code\\exp5_3_data\\20261116_dt_record_step6_to_be_filled_ps_impute.csv'
    df_mm = pd.read_csv(many_method_file_impute)
    df_similar = pd.read_csv(similar_impute)
    
    y_rc = df_mm['verbal_rutledge_ceil'].values.tolist()
    y_rf = df_mm['verbal_rutledge_floor'].values.tolist()
    y_rr = df_mm['verbal_rutledge_round'].values.tolist()
    y_pa = df_mm['verbal_paul'].values.tolist()
    y_mc = df_mm['verbal_meredith_ceil'].values.tolist()
    y_mf = df_mm['verbal_meredith_floor'].values.tolist()
    y_mr = df_mm['verbal_meredith_round'].values.tolist()
    y_ps = df_similar['verbal_similar'].values.tolist()
    
    # # rc vs rf
    # same_rc_rf = sum(1 for a, b in zip(y_rc, y_rf) if a == b) / len(y_rc)
    # lower_same_rc_rf, upper_same_rc_rf = bootstrap_ci(y_rc, y_rf, metrics='same')
    # kappa_rc_rf = cohen_kappa_score(y_rc, y_rf, weights='quadratic')
    # lower_kappa_rc_rf, upper_kappa_rc_rf = bootstrap_ci(y_rc, y_rf, metrics='kappa')
    # mae_rc_rf = mean_absolute_error(y_rc, y_rf)
    # lower_mae_rc_rf, upper_mae_rc_rf = bootstrap_ci(y_rc, y_rf, metrics='mae')
    # print(f'rc vs rf: {same_rc_rf:.4f} ({lower_same_rc_rf:.4f}, {upper_same_rc_rf:.4f}), {kappa_rc_rf:.4f} ({lower_kappa_rc_rf:.4f}, {upper_kappa_rc_rf:.4f}), {mae_rc_rf:.4f} ({lower_mae_rc_rf:.4f}, {upper_mae_rc_rf:.4f})')
    
    # # rc vs rr
    # same_rc_rr = sum(1 for a, b in zip(y_rc, y_rr) if a == b) / len(y_rc)
    # lower_same_rc_rr, upper_same_rc_rr = bootstrap_ci(y_rc, y_rr, metrics='same')
    # kappa_rc_rr = cohen_kappa_score(y_rc, y_rr, weights='quadratic')
    # lower_kappa_rc_rr, upper_kappa_rc_rr = bootstrap_ci(y_rc, y_rr, metrics='kappa')
    # mae_rc_rr = mean_absolute_error(y_rc, y_rr)
    # lower_mae_rc_rr, upper_mae_rc_rr = bootstrap_ci(y_rc, y_rr, metrics='mae')
    # print(f'rc vs rr: {same_rc_rr:.4f} ({lower_same_rc_rr:.4f}, {upper_same_rc_rr:.4f}), {kappa_rc_rr:.4f} ({lower_kappa_rc_rr:.4f}, {upper_kappa_rc_rr:.4f}), {mae_rc_rr:.4f} ({lower_mae_rc_rr:.4f}, {upper_mae_rc_rr:.4f})')
    
    # # rc vs pa
    # same_rc_pa = sum(1 for a, b in zip(y_rc, y_pa) if a == b) / len(y_rc)
    # lower_same_rc_pa, upper_same_rc_pa = bootstrap_ci(y_rc, y_pa, metrics='same')
    # kappa_rc_pa = cohen_kappa_score(y_rc, y_pa, weights='quadratic')
    # lower_kappa_rc_pa, upper_kappa_rc_pa = bootstrap_ci(y_rc, y_pa, metrics='kappa')
    # mae_rc_pa = mean_absolute_error(y_rc, y_pa)
    # lower_mae_rc_pa, upper_mae_rc_pa = bootstrap_ci(y_rc, y_pa, metrics='mae')
    # print(f'rc vs pa: {same_rc_pa:.4f} ({lower_same_rc_pa:.4f}, {upper_same_rc_pa:.4f}), {kappa_rc_pa:.4f} ({lower_kappa_rc_pa:.4f}, {upper_kappa_rc_pa:.4f}), {mae_rc_pa:.4f} ({lower_mae_rc_pa:.4f}, {upper_mae_rc_pa:.4f})')
    
    # # rc vs mc
    # same_rc_mc = sum(1 for a, b in zip(y_rc, y_mc) if a == b) / len(y_rc)
    # lower_same_rc_mc, upper_same_rc_mc = bootstrap_ci(y_rc, y_mc, metrics='same')
    # kappa_rc_mc = cohen_kappa_score(y_rc, y_mc, weights='quadratic')
    # lower_kappa_rc_mc, upper_kappa_rc_mc = bootstrap_ci(y_rc, y_mc, metrics='kappa')
    # mae_rc_mc = mean_absolute_error(y_rc, y_mc)
    # lower_mae_rc_mc, upper_mae_rc_mc = bootstrap_ci(y_rc, y_mc, metrics='mae')
    # print(f'rc vs mc: {same_rc_mc:.4f} ({lower_same_rc_mc:.4f}, {upper_same_rc_mc:.4f}), {kappa_rc_mc:.4f} ({lower_kappa_rc_mc:.4f}, {upper_kappa_rc_mc:.4f}), {mae_rc_mc:.4f} ({lower_mae_rc_mc:.4f}, {upper_mae_rc_mc:.4f})')
    
    # # rc vs mf
    # same_rc_mf = sum(1 for a, b in zip(y_rc, y_mf) if a == b) / len(y_rc)
    # lower_same_rc_mf, upper_same_rc_mf = bootstrap_ci(y_rc, y_mf, metrics='same')
    # kappa_rc_mf = cohen_kappa_score(y_rc, y_mf, weights='quadratic')
    # lower_kappa_rc_mf, upper_kappa_rc_mf = bootstrap_ci(y_rc, y_mf, metrics='kappa')
    # mae_rc_mf = mean_absolute_error(y_rc, y_mf)
    # lower_mae_rc_mf, upper_mae_rc_mf = bootstrap_ci(y_rc, y_mf, metrics='mae')
    # print(f'rc vs mf: {same_rc_mf:.4f} ({lower_same_rc_mf:.4f}, {upper_same_rc_mf:.4f}), {kappa_rc_mf:.4f} ({lower_kappa_rc_mf:.4f}, {upper_kappa_rc_mf:.4f}), {mae_rc_mf:.4f} ({lower_mae_rc_mf:.4f}, {upper_mae_rc_mf:.4f})')
    
    # # rc vs mr
    # same_rc_mr = sum(1 for a, b in zip(y_rc, y_mr) if a == b) / len(y_rc)
    # lower_same_rc_mr, upper_same_rc_mr = bootstrap_ci(y_rc, y_mr, metrics='same')
    # kappa_rc_mr = cohen_kappa_score(y_rc, y_mr, weights='quadratic')
    # lower_kappa_rc_mr, upper_kappa_rc_mr = bootstrap_ci(y_rc, y_mr, metrics='kappa')
    # mae_rc_mr = mean_absolute_error(y_rc, y_mr)
    # lower_mae_rc_mr, upper_mae_rc_mr = bootstrap_ci(y_rc, y_mr, metrics='mae')
    # print(f'rc vs mr: {same_rc_mr:.4f} ({lower_same_rc_mr:.4f}, {upper_same_rc_mr:.4f}), {kappa_rc_mr:.4f} ({lower_kappa_rc_mr:.4f}, {upper_kappa_rc_mr:.4f}), {mae_rc_mr:.4f} ({lower_mae_rc_mr:.4f}, {upper_mae_rc_mr:.4f})')

    # # rc vs ps
    # same_rc_ps = sum(1 for a, b in zip(y_rc, y_ps) if a == b) / len(y_rc)
    # lower_same_rc_ps, upper_same_rc_ps = bootstrap_ci(y_rc, y_ps, metrics='same')
    # kappa_rc_ps = cohen_kappa_score(y_rc, y_ps, weights='quadratic')
    # lower_kappa_rc_ps, upper_kappa_rc_ps = bootstrap_ci(y_rc, y_ps, metrics='kappa')
    # mae_rc_ps = mean_absolute_error(y_rc, y_ps)
    # lower_mae_rc_ps, upper_mae_rc_ps = bootstrap_ci(y_rc, y_ps, metrics='mae')
    # print(f'rc vs ps: {same_rc_ps:.4f} ({lower_same_rc_ps:.4f}, {upper_same_rc_ps:.4f}), {kappa_rc_ps:.4f} ({lower_kappa_rc_ps:.4f}, {upper_kappa_rc_ps:.4f}), {mae_rc_ps:.4f} ({lower_mae_rc_ps:.4f}, {upper_mae_rc_ps:.4f})')
    
    # # rf vs rr
    # same_rf_rr = sum(1 for a, b in zip(y_rf, y_rr) if a == b) / len(y_rf)
    # lower_same_rf_rr, upper_same_rf_rr = bootstrap_ci(y_rf, y_rr, metrics='same')
    # kappa_rf_rr = cohen_kappa_score(y_rf, y_rr, weights='quadratic')
    # lower_kappa_rf_rr, upper_kappa_rf_rr = bootstrap_ci(y_rf, y_rr, metrics='kappa')
    # mae_rf_rr = mean_absolute_error(y_rf, y_rr)
    # lower_mae_rf_rr, upper_mae_rf_rr = bootstrap_ci(y_rf, y_rr, metrics='mae')
    # print(f'rf vs rr: {same_rf_rr:.4f} ({lower_same_rf_rr:.4f}, {upper_same_rf_rr:.4f}), {kappa_rf_rr:.4f} ({lower_kappa_rf_rr:.4f}, {upper_kappa_rf_rr:.4f}), {mae_rf_rr:.4f} ({lower_mae_rf_rr:.4f}, {upper_mae_rf_rr:.4f})')
    
    # # rf vs pa
    # same_rf_pa = sum(1 for a, b in zip(y_rf, y_pa) if a == b) / len(y_rf)
    # lower_same_rf_pa, upper_same_rf_pa = bootstrap_ci(y_rf, y_pa, metrics='same')
    # kappa_rf_pa = cohen_kappa_score(y_rf, y_pa, weights='quadratic')
    # lower_kappa_rf_pa, upper_kappa_rf_pa = bootstrap_ci(y_rf, y_pa, metrics='kappa')
    # mae_rf_pa = mean_absolute_error(y_rf, y_pa)
    # lower_mae_rf_pa, upper_mae_rf_pa = bootstrap_ci(y_rf, y_pa, metrics='mae')
    # print(f'rf vs pa: {same_rf_pa:.4f} ({lower_same_rf_pa:.4f}, {upper_same_rf_pa:.4f}), {kappa_rf_pa:.4f} ({lower_kappa_rf_pa:.4f}, {upper_kappa_rf_pa:.4f}), {mae_rf_pa:.4f} ({lower_mae_rf_pa:.4f}, {upper_mae_rf_pa:.4f})')
    
    # # rf vs mc
    # same_rf_mc = sum(1 for a, b in zip(y_rf, y_mc) if a == b) / len(y_rf)
    # lower_same_rf_mc, upper_same_rf_mc = bootstrap_ci(y_rf, y_mc, metrics='same')
    # kappa_rf_mc = cohen_kappa_score(y_rf, y_mc, weights='quadratic')
    # lower_kappa_rf_mc, upper_kappa_rf_mc = bootstrap_ci(y_rf, y_mc, metrics='kappa')
    # mae_rf_mc = mean_absolute_error(y_rf, y_mc)
    # lower_mae_rf_mc, upper_mae_rf_mc = bootstrap_ci(y_rf, y_mc, metrics='mae')
    # print(f'rf vs mc: {same_rf_mc:.4f} ({lower_same_rf_mc:.4f}, {upper_same_rf_mc:.4f}), {kappa_rf_mc:.4f} ({lower_kappa_rf_mc:.4f}, {upper_kappa_rf_mc:.4f}), {mae_rf_mc:.4f} ({lower_mae_rf_mc:.4f}, {upper_mae_rf_mc:.4f})')
    
    # # rf vs mf
    # same_rf_mf = sum(1 for a, b in zip(y_rf, y_mf) if a == b) / len(y_rf)
    # lower_same_rf_mf, upper_same_rf_mf = bootstrap_ci(y_rf, y_mf, metrics='same')
    # kappa_rf_mf = cohen_kappa_score(y_rf, y_mf, weights='quadratic')
    # lower_kappa_rf_mf, upper_kappa_rf_mf = bootstrap_ci(y_rf, y_mf, metrics='kappa')
    # mae_rf_mf = mean_absolute_error(y_rf, y_mf)
    # lower_mae_rf_mf, upper_mae_rf_mf = bootstrap_ci(y_rf, y_mf, metrics='mae')
    # print(f'rf vs mf: {same_rf_mf:.4f} ({lower_same_rf_mf:.4f}, {upper_same_rf_mf:.4f}), {kappa_rf_mf:.4f} ({lower_kappa_rf_mf:.4f}, {upper_kappa_rf_mf:.4f}), {mae_rf_mf:.4f} ({lower_mae_rf_mf:.4f}, {upper_mae_rf_mf:.4f})')
    
    # # rf vs mr
    # same_rf_mr = sum(1 for a, b in zip(y_rf, y_mr) if a == b) / len(y_rf)
    # lower_same_rf_mr, upper_same_rf_mr = bootstrap_ci(y_rf, y_mr, metrics='same')
    # kappa_rf_mr = cohen_kappa_score(y_rf, y_mr, weights='quadratic')
    # lower_kappa_rf_mr, upper_kappa_rf_mr = bootstrap_ci(y_rf, y_mr, metrics='kappa')
    # mae_rf_mr = mean_absolute_error(y_rf, y_mr)
    # lower_mae_rf_mr, upper_mae_rf_mr = bootstrap_ci(y_rf, y_mr, metrics='mae')
    # print(f'rf vs mr: {same_rf_mr:.4f} ({lower_same_rf_mr:.4f}, {upper_same_rf_mr:.4f}), {kappa_rf_mr:.4f} ({lower_kappa_rf_mr:.4f}, {upper_kappa_rf_mr:.4f}), {mae_rf_mr:.4f} ({lower_mae_rf_mr:.4f}, {upper_mae_rf_mr:.4f})')
    
    # # rf vs ps
    # same_rf_ps = sum(1 for a, b in zip(y_rf, y_ps) if a == b) / len(y_rf)
    # lower_same_rf_ps, upper_same_rf_ps = bootstrap_ci(y_rf, y_ps, metrics='same')
    # kappa_rf_ps = cohen_kappa_score(y_rf, y_ps, weights='quadratic')
    # lower_kappa_rf_ps, upper_kappa_rf_ps = bootstrap_ci(y_rf, y_ps, metrics='kappa')
    # mae_rf_ps = mean_absolute_error(y_rf, y_ps)
    # lower_mae_rf_ps, upper_mae_rf_ps = bootstrap_ci(y_rf, y_ps, metrics='mae')
    # print(f'rf vs ps: {same_rf_ps:.4f} ({lower_same_rf_ps:.4f}, {upper_same_rf_ps:.4f}), {kappa_rf_ps:.4f} ({lower_kappa_rf_ps:.4f}, {upper_kappa_rf_ps:.4f}), {mae_rf_ps:.4f} ({lower_mae_rf_ps:.4f}, {upper_mae_rf_ps:.4f})')
    
    # # rr vs pa
    # same_rr_pa = sum(1 for a, b in zip(y_rr, y_pa) if a == b) / len(y_rr)
    # lower_same_rr_pa, upper_same_rr_pa = bootstrap_ci(y_rr, y_pa, metrics='same')
    # kappa_rr_pa = cohen_kappa_score(y_rr, y_pa, weights='quadratic')
    # lower_kappa_rr_pa, upper_kappa_rr_pa = bootstrap_ci(y_rr, y_pa, metrics='kappa')
    # mae_rr_pa = mean_absolute_error(y_rr, y_pa)
    # lower_mae_rr_pa, upper_mae_rr_pa = bootstrap_ci(y_rr, y_pa, metrics='mae')
    # print(f'rr vs pa: {same_rr_pa:.4f} ({lower_same_rr_pa:.4f}, {upper_same_rr_pa:.4f}), {kappa_rr_pa:.4f} ({lower_kappa_rr_pa:.4f}, {upper_kappa_rr_pa:.4f}), {mae_rr_pa:.4f} ({lower_mae_rr_pa:.4f}, {upper_mae_rr_pa:.4f})')
    
    # # rr vs mc
    # same_rr_mc = sum(1 for a, b in zip(y_rr, y_mc) if a == b) / len(y_rr)
    # lower_same_rr_mc, upper_same_rr_mc = bootstrap_ci(y_rr, y_mc, metrics='same')
    # kappa_rr_mc = cohen_kappa_score(y_rr, y_mc, weights='quadratic')
    # lower_kappa_rr_mc, upper_kappa_rr_mc = bootstrap_ci(y_rr, y_mc, metrics='kappa')
    # mae_rr_mc = mean_absolute_error(y_rr, y_mc)
    # lower_mae_rr_mc, upper_mae_rr_mc = bootstrap_ci(y_rr, y_mc, metrics='mae')
    # print(f'rr vs mc: {same_rr_mc:.4f} ({lower_same_rr_mc:.4f}, {upper_same_rr_mc:.4f}), {kappa_rr_mc:.4f} ({lower_kappa_rr_mc:.4f}, {upper_kappa_rr_mc:.4f}), {mae_rr_mc:.4f} ({lower_mae_rr_mc:.4f}, {upper_mae_rr_mc:.4f})')
    
    # rr vs mf
    same_rr_mf = sum(1 for a, b in zip(y_rr, y_mf) if a == b) / len(y_rr)
    lower_same_rr_mf, upper_same_rr_mf = bootstrap_ci(y_rr, y_mf, metrics='same')
    kappa_rr_mf = cohen_kappa_score(y_rr, y_mf, weights='quadratic')
    lower_kappa_rr_mf, upper_kappa_rr_mf = bootstrap_ci(y_rr, y_mf, metrics='kappa')
    mae_rr_mf = mean_absolute_error(y_rr, y_mf)
    lower_mae_rr_mf, upper_mae_rr_mf = bootstrap_ci(y_rr, y_mf, metrics='mae')
    print(f'rr vs mf: {same_rr_mf:.4f} ({lower_same_rr_mf:.4f}, {upper_same_rr_mf:.4f}), {kappa_rr_mf:.4f} ({lower_kappa_rr_mf:.4f}, {upper_kappa_rr_mf:.4f}), {mae_rr_mf:.4f} ({lower_mae_rr_mf:.4f}, {upper_mae_rr_mf:.4f})')
    
    # rr vs mr
    same_rr_mr = sum(1 for a, b in zip(y_rr, y_mr) if a == b) / len(y_rr)
    lower_same_rr_mr, upper_same_rr_mr = bootstrap_ci(y_rr, y_mr, metrics='same')
    kappa_rr_mr = cohen_kappa_score(y_rr, y_mr, weights='quadratic')
    lower_kappa_rr_mr, upper_kappa_rr_mr = bootstrap_ci(y_rr, y_mr, metrics='kappa')
    mae_rr_mr = mean_absolute_error(y_rr, y_mr)
    lower_mae_rr_mr, upper_mae_rr_mr = bootstrap_ci(y_rr, y_mr, metrics='mae')
    print(f'rr vs mr: {same_rr_mr:.4f} ({lower_same_rr_mr:.4f}, {upper_same_rr_mr:.4f}), {kappa_rr_mr:.4f} ({lower_kappa_rr_mr:.4f}, {upper_kappa_rr_mr:.4f}), {mae_rr_mr:.4f} ({lower_mae_rr_mr:.4f}, {upper_mae_rr_mr:.4f})')
    
    # rr vs ps
    same_rr_ps = sum(1 for a, b in zip(y_rr, y_ps) if a == b) / len(y_rr)
    lower_same_rr_ps, upper_same_rr_ps = bootstrap_ci(y_rr, y_ps, metrics='same')
    kappa_rr_ps = cohen_kappa_score(y_rr, y_ps, weights='quadratic')
    lower_kappa_rr_ps, upper_kappa_rr_ps = bootstrap_ci(y_rr, y_ps, metrics='kappa')
    mae_rr_ps = mean_absolute_error(y_rr, y_ps)
    lower_mae_rr_ps, upper_mae_rr_ps = bootstrap_ci(y_rr, y_ps, metrics='mae')
    print(f'rr vs ps: {same_rr_ps:.4f} ({lower_same_rr_ps:.4f}, {upper_same_rr_ps:.4f}), {kappa_rr_ps:.4f} ({lower_kappa_rr_ps:.4f}, {upper_kappa_rr_ps:.4f}), {mae_rr_ps:.4f} ({lower_mae_rr_ps:.4f}, {upper_mae_rr_ps:.4f})')
    
    # pa vs mc
    same_pa_mc = sum(1 for a, b in zip(y_pa, y_mc) if a == b) / len(y_pa)
    lower_same_pa_mc, upper_same_pa_mc = bootstrap_ci(y_pa, y_mc, metrics='same')
    kappa_pa_mc = cohen_kappa_score(y_pa, y_mc, weights='quadratic')
    lower_kappa_pa_mc, upper_kappa_pa_mc = bootstrap_ci(y_pa, y_mc, metrics='kappa')
    mae_pa_mc = mean_absolute_error(y_pa, y_mc)
    lower_mae_pa_mc, upper_mae_pa_mc = bootstrap_ci(y_pa, y_mc, metrics='mae')
    print(f'pa vs mc: {same_pa_mc:.4f} ({lower_same_pa_mc:.4f}, {upper_same_pa_mc:.4f}), {kappa_pa_mc:.4f} ({lower_kappa_pa_mc:.4f}, {upper_kappa_pa_mc:.4f}), {mae_pa_mc:.4f} ({lower_mae_pa_mc:.4f}, {upper_mae_pa_mc:.4f})')
    
    # pa vs mf
    same_pa_mf = sum(1 for a, b in zip(y_pa, y_mf) if a == b) / len(y_pa)
    lower_same_pa_mf, upper_same_pa_mf = bootstrap_ci(y_pa, y_mf, metrics='same')
    kappa_pa_mf = cohen_kappa_score(y_pa, y_mf, weights='quadratic')
    lower_kappa_pa_mf, upper_kappa_pa_mf = bootstrap_ci(y_pa, y_mf, metrics='kappa')
    mae_pa_mf = mean_absolute_error(y_pa, y_mf)
    lower_mae_pa_mf, upper_mae_pa_mf = bootstrap_ci(y_pa, y_mf, metrics='mae')
    print(f'pa vs mf: {same_pa_mf:.4f} ({lower_same_pa_mf:.4f}, {upper_same_pa_mf:.4f}), {kappa_pa_mf:.4f} ({lower_kappa_pa_mf:.4f}, {upper_kappa_pa_mf:.4f}), {mae_pa_mf:.4f} ({lower_mae_pa_mf:.4f}, {upper_mae_pa_mf:.4f})')
    
    
    # pa vs mr
    same_pa_mr = sum(1 for a, b in zip(y_pa, y_mr) if a == b) / len(y_pa)
    lower_same_pa_mr, upper_same_pa_mr = bootstrap_ci(y_pa, y_mr, metrics='same')
    kappa_pa_mr = cohen_kappa_score(y_pa, y_mr, weights='quadratic')
    lower_kappa_pa_mr, upper_kappa_pa_mr = bootstrap_ci(y_pa, y_mr, metrics='kappa')
    mae_pa_mr = mean_absolute_error(y_pa, y_mr)
    lower_mae_pa_mr, upper_mae_pa_mr = bootstrap_ci(y_pa, y_mr, metrics='mae')
    print(f'pa vs mr: {same_pa_mr:.4f} ({lower_same_pa_mr:.4f}, {upper_same_pa_mr:.4f}), {kappa_pa_mr:.4f} ({lower_kappa_pa_mr:.4f}, {upper_kappa_pa_mr:.4f}), {mae_pa_mr:.4f} ({lower_mae_pa_mr:.4f}, {upper_mae_pa_mr:.4f})')
    
    # pa vs ps
    same_pa_ps = sum(1 for a, b in zip(y_pa, y_ps) if a == b) / len(y_pa)
    lower_same_pa_ps, upper_same_pa_ps = bootstrap_ci(y_pa, y_ps, metrics='same')
    kappa_pa_ps = cohen_kappa_score(y_pa, y_ps, weights='quadratic')
    lower_kappa_pa_ps, upper_kappa_pa_ps = bootstrap_ci(y_pa, y_ps, metrics='kappa')
    mae_pa_ps = mean_absolute_error(y_pa, y_ps)
    lower_mae_pa_ps, upper_mae_pa_ps = bootstrap_ci(y_pa, y_ps, metrics='mae')
    print(f'pa vs ps: {same_pa_ps:.4f} ({lower_same_pa_ps:.4f}, {upper_same_pa_ps:.4f}), {kappa_pa_ps:.4f} ({lower_kappa_pa_ps:.4f}, {upper_kappa_pa_ps:.4f}), {mae_pa_ps:.4f} ({lower_mae_pa_ps:.4f}, {upper_mae_pa_ps:.4f})')
    
    # mc vs mf
    same_mc_mf = sum(1 for a, b in zip(y_mc, y_mf) if a == b) / len(y_mc)
    lower_same_mc_mf, upper_same_mc_mf = bootstrap_ci(y_mc, y_mf, metrics='same')
    kappa_mc_mf = cohen_kappa_score(y_mc, y_mf, weights='quadratic')
    lower_kappa_mc_mf, upper_kappa_mc_mf = bootstrap_ci(y_mc, y_mf, metrics='kappa')
    mae_mc_mf = mean_absolute_error(y_mc, y_mf)
    lower_mae_mc_mf, upper_mae_mc_mf = bootstrap_ci(y_mc, y_mf, metrics='mae')
    print(f'mc vs mf: {same_mc_mf:.4f} ({lower_same_mc_mf:.4f}, {upper_same_mc_mf:.4f}), {kappa_mc_mf:.4f} ({lower_kappa_mc_mf:.4f}, {upper_kappa_mc_mf:.4f}), {mae_mc_mf:.4f} ({lower_mae_mc_mf:.4f}, {upper_mae_mc_mf:.4f})')
    
    # mc vs mr
    same_mc_mr = sum(1 for a, b in zip(y_mc, y_mr) if a == b) / len(y_mc)
    lower_same_mc_mr, upper_same_mc_mr = bootstrap_ci(y_mc, y_mr, metrics='same')
    kappa_mc_mr = cohen_kappa_score(y_mc, y_mr, weights='quadratic')
    lower_kappa_mc_mr, upper_kappa_mc_mr = bootstrap_ci(y_mc, y_mr, metrics='kappa')
    mae_mc_mr = mean_absolute_error(y_mc, y_mr)
    lower_mae_mc_mr, upper_mae_mc_mr = bootstrap_ci(y_mc, y_mr, metrics='mae')
    print(f'mc vs mr: {same_mc_mr:.4f} ({lower_same_mc_mr:.4f}, {upper_same_mc_mr:.4f}), {kappa_mc_mr:.4f} ({lower_kappa_mc_mr:.4f}, {upper_kappa_mc_mr:.4f}), {mae_mc_mr:.4f} ({lower_mae_mc_mr:.4f}, {upper_mae_mc_mr:.4f})')
    
    # mc vs ps
    same_mc_ps = sum(1 for a, b in zip(y_mc, y_ps) if a == b) / len(y_mc)
    lower_same_mc_ps, upper_same_mc_ps = bootstrap_ci(y_mc, y_ps, metrics='same')
    kappa_mc_ps = cohen_kappa_score(y_mc, y_ps, weights='quadratic')
    lower_kappa_mc_ps, upper_kappa_mc_ps = bootstrap_ci(y_mc, y_ps, metrics='kappa')
    mae_mc_ps = mean_absolute_error(y_mc, y_ps)
    lower_mae_mc_ps, upper_mae_mc_ps = bootstrap_ci(y_mc, y_ps, metrics='mae')
    print(f'mc vs ps: {same_mc_ps:.4f} ({lower_same_mc_ps:.4f}, {upper_same_mc_ps:.4f}), {kappa_mc_ps:.4f} ({lower_kappa_mc_ps:.4f}, {upper_kappa_mc_ps:.4f}), {mae_mc_ps:.4f} ({lower_mae_mc_ps:.4f}, {upper_mae_mc_ps:.4f})')
    
    # mf vs mr
    same_mf_mr = sum(1 for a, b in zip(y_mf, y_mr) if a == b) / len(y_mf)
    lower_same_mf_mr, upper_same_mf_mr = bootstrap_ci(y_mf, y_mr, metrics='same')
    kappa_mf_mr = cohen_kappa_score(y_mf, y_mr, weights='quadratic')
    lower_kappa_mf_mr, upper_kappa_mf_mr = bootstrap_ci(y_mf, y_mr, metrics='kappa')
    mae_mf_mr = mean_absolute_error(y_mf, y_mr)
    lower_mae_mf_mr, upper_mae_mf_mr = bootstrap_ci(y_mf, y_mr, metrics='mae')
    print(f'mf vs mr: {same_mf_mr:.4f} ({lower_same_mf_mr:.4f}, {upper_same_mf_mr:.4f}), {kappa_mf_mr:.4f} ({lower_kappa_mf_mr:.4f}, {upper_kappa_mf_mr:.4f}), {mae_mf_mr:.4f} ({lower_mae_mf_mr:.4f}, {upper_mae_mf_mr:.4f})')
    
    # mf vs ps
    same_mf_ps = sum(1 for a, b in zip(y_mf, y_ps) if a == b) / len(y_mf)
    lower_same_mf_ps, upper_same_mf_ps = bootstrap_ci(y_mf, y_ps, metrics='same')
    kappa_mf_ps = cohen_kappa_score(y_mf, y_ps, weights='quadratic')
    lower_kappa_mf_ps, upper_kappa_mf_ps = bootstrap_ci(y_mf, y_ps, metrics='kappa')
    mae_mf_ps = mean_absolute_error(y_mf, y_ps)
    lower_mae_mf_ps, upper_mae_mf_ps = bootstrap_ci(y_mf, y_ps, metrics='mae')
    print(f'mf vs ps: {same_mf_ps:.4f} ({lower_same_mf_ps:.4f}, {upper_same_mf_ps:.4f}), {kappa_mf_ps:.4f} ({lower_kappa_mf_ps:.4f}, {upper_kappa_mf_ps:.4f}), {mae_mf_ps:.4f} ({lower_mae_mf_ps:.4f}, {upper_mae_mf_ps:.4f})')
    
    # mr vs ps
    same_mr_ps = sum(1 for a, b in zip(y_mr, y_ps) if a == b) / len(y_mr)
    lower_same_mr_ps, upper_same_mr_ps = bootstrap_ci(y_mr, y_ps, metrics='same')
    kappa_mr_ps = cohen_kappa_score(y_mr, y_ps, weights='quadratic')
    lower_kappa_mr_ps, upper_kappa_mr_ps = bootstrap_ci(y_mr, y_ps, metrics='kappa')
    mae_mr_ps = mean_absolute_error(y_mr, y_ps)
    lower_mae_mr_ps, upper_mae_mr_ps = bootstrap_ci(y_mr, y_ps, metrics='mae')
    print(f'mr vs ps: {same_mr_ps:.4f} ({lower_same_mr_ps:.4f}, {upper_same_mr_ps:.4f}), {kappa_mr_ps:.4f} ({lower_kappa_mr_ps:.4f}, {upper_kappa_mr_ps:.4f}), {mae_mr_ps:.4f} ({lower_mae_mr_ps:.4f}, {upper_mae_mr_ps:.4f})')