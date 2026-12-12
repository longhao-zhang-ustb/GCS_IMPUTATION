import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
import numpy as np

if __name__ == '__main__':
    # 需要填充的生命体征列
    vital_cols = ['temperature','heart_rate', 'breathing', 'Blood_oxygen_saturation', 'Blood_pressure_high', 'Blood_pressure_low', 'Left_pupil_size', 'Right_pupil_size']
    miss_file = r'exp5_code\\data\\20261116_dt_record_step6_to_be_filled.csv'
    df_miss = pd.read_csv(miss_file)
    not_miss_file = r'exp5_code\\data\\20261116_dt_record_step6_control.csv'
    df_not_miss = pd.read_csv(not_miss_file)
    
    # 根据PATIENT_ID分组
    df_miss = df_miss.groupby(['subject_id']).agg(
        age=('age', 'mean'),
        gender=('gender', 'first'),
        # 生命体征：取均值
        temperature=('temperature', 'mean'),
        heart_rate=('heart_rate', 'mean'),
        resp_rate=('resp_rate', 'mean'),
        spo2=('spo2', 'mean'),
        sbp=('sbp', 'mean'),
        dbp=('dbp', 'mean'),
        # 意识/评分：取众数
        consciousness=('consciousness', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        gcs_eyes=("gcs_eyes", lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        gcs_motor=('gcs_motor', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        gcs_verbal=('gcs_verbal', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        # 瞳孔大小：取均值
        left_pupil_size=('left_pupil_size', 'mean'),
        right_pupil_size=('right_pupil_size', 'mean'),
    ).reset_index()
    
    df_not_miss = df_not_miss.groupby(['subject_id']).agg(
        age=('age', 'mean'),
        gender=('gender', 'first'),
        # 生命体征：取均值
        temperature=('temperature', 'mean'),
        heart_rate=('heart_rate', 'mean'),
        resp_rate=('resp_rate', 'mean'),
        spo2=('spo2', 'mean'),
        sbp=('sbp', 'mean'),
        dbp=('dbp', 'mean'),
        # 意识/评分：取众数
        consciousness=('consciousness', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        gcs_eyes=("gcs_eyes", lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        gcs_motor=('gcs_motor', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        gcs_verbal=('gcs_verbal', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        # 瞳孔大小：取均值
        left_pupil_size=('left_pupil_size', 'mean'),
        right_pupil_size=('right_pupil_size', 'mean'),
    ).reset_index()
    
    # 两组患者人数
    print('参照组患者人数:', df_not_miss['subject_id'].nunique())
    print('填充组患者人数:', df_miss['subject_id'].nunique())
    
    # 统计年龄分布
    print('-----参照组年龄的分布统计-----')
    print('中位数:', df_not_miss['age'].median())
    print('Q1:', df_not_miss['age'].quantile(0.25))
    print('Q3:', df_not_miss['age'].quantile(0.75))
    print('------填充组年龄的分布统计-----')
    print('中位数:', df_miss['age'].median())
    print('Q1:', df_miss['age'].quantile(0.25))
    print('Q3:', df_miss['age'].quantile(0.75))
    # 检查年龄分布是否差异显著
    p_value = mannwhitneyu(df_not_miss['age'], df_miss['age'], alternative='two-sided')
    print('年龄分布差异显著:', p_value)
    
    # 统计性别分布
    print('-----参照组性别分布统计-----')
    print('女:', df_not_miss['gender'].value_counts()['F'])
    print('男:', df_not_miss['gender'].value_counts()['M'])
    print('------填充组性别分布统计-----')
    print('女:', df_miss['gender'].value_counts()['F'])
    print('男:', df_miss['gender'].value_counts()['M'])
    table = np.array([[df_not_miss['gender'].value_counts()['M'], df_not_miss['gender'].value_counts()['F']],
                      [df_miss['gender'].value_counts()['M'], df_miss['gender'].value_counts()['F']]])
    # 检查性别分布是否差异显著
    p_value = chi2_contingency(table, correction=False)
    print('性别分布差异显著:', p_value)
    
    # 统计体温分布
    print('-----参照组体温的分布统计-----')
    print('中位数:', df_not_miss['temperature'].median())
    print('Q1:', df_not_miss['temperature'].quantile(0.25))
    print('Q3:', df_not_miss['temperature'].quantile(0.75))
    print('------填充组体温的分布统计-----')
    print('中位数:', df_miss['temperature'].median())
    print('Q1:', df_miss['temperature'].quantile(0.25))
    print('Q3:', df_miss['temperature'].quantile(0.75))
    # 检查体温分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['temperature'], df_miss['temperature'], alternative='two-sided', nan_policy='omit')
    print('体温分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 统计心率分布
    print('-----参照组心率的分布统计-----')
    print('中位数:', df_not_miss['heart_rate'].median())
    print('Q1:', df_not_miss['heart_rate'].quantile(0.25))
    print('Q3:', df_not_miss['heart_rate'].quantile(0.75))
    print('------填充组心率的分布统计-----')
    print('中位数:', df_miss['heart_rate'].median())
    print('Q1:', df_miss['heart_rate'].quantile(0.25))
    print('Q3:', df_miss['heart_rate'].quantile(0.75))
    # 检查心率分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['heart_rate'], df_miss['heart_rate'], alternative='two-sided', nan_policy='omit')
    print('心率分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 统计呼吸频率分布
    print('-----参照组呼吸频率的分布统计-----')
    print('中位数:', df_not_miss['resp_rate'].median())
    print('Q1:', df_not_miss['resp_rate'].quantile(0.25))
    print('Q3:', df_not_miss['resp_rate'].quantile(0.75))
    print('------填充组呼吸频率的分布统计-----')
    print('中位数:', df_miss['resp_rate'].median())
    print('Q1:', df_miss['resp_rate'].quantile(0.25))
    print('Q3:', df_miss['resp_rate'].quantile(0.75))
    # 检查呼吸频率分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['resp_rate'], df_miss['resp_rate'], alternative='two-sided', nan_policy='omit')
    print('呼吸频率分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 统计血氧饱和度分布
    print('-----参照组血氧饱和度的分布统计-----')
    print('中位数:', df_not_miss['spo2'].median())
    print('Q1:', df_not_miss['spo2'].quantile(0.25))
    print('Q3:', df_not_miss['spo2'].quantile(0.75))
    print('------填充组血氧饱和度的分布统计-----')
    print('中位数:', df_miss['spo2'].median())
    print('Q1:', df_miss['spo2'].quantile(0.25))
    print('Q3:', df_miss['spo2'].quantile(0.75))
    # 检查血氧饱和度分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['spo2'], df_miss['spo2'], alternative='two-sided', nan_policy='omit')
    print('血氧饱和度分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 统计收缩压分布
    print('-----参照组收缩压的分布统计-----')
    print('中位数:', df_not_miss['sbp'].median())
    print('Q1:', df_not_miss['sbp'].quantile(0.25))
    print('Q3:', df_not_miss['sbp'].quantile(0.75))
    print('------填充组收缩压的分布统计-----')
    print('中位数:', df_miss['sbp'].median())
    print('Q1:', df_miss['sbp'].quantile(0.25))
    print('Q3:', df_miss['sbp'].quantile(0.75))
    # 检查收缩压分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['sbp'], df_miss['sbp'], alternative='two-sided', nan_policy='omit')
    print('收缩压分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 统计舒张压分布
    print('-----参照组舒张压的分布统计-----')
    print('中位数:', df_not_miss['dbp'].median())
    print('Q1:', df_not_miss['dbp'].quantile(0.25))
    print('Q3:', df_not_miss['dbp'].quantile(0.75))
    print('------填充组舒张压的分布统计-----')
    print('中位数:', df_miss['dbp'].median())
    print('Q1:', df_miss['dbp'].quantile(0.25))
    print('Q3:', df_miss['dbp'].quantile(0.75))
    # 检查舒张压分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['dbp'], df_miss['dbp'], alternative='two-sided', nan_policy='omit')
    print('舒张压分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 左眼瞳孔直径
    print('-----参照组左眼瞳孔直径的分布统计-----')
    print('中位数:', df_not_miss['left_pupil_size'].median())
    print('Q1:', df_not_miss['left_pupil_size'].quantile(0.25))
    print('Q3:', df_not_miss['left_pupil_size'].quantile(0.75))
    print('------填充组左眼瞳孔直径的分布统计-----')
    print('中位数:', df_miss['left_pupil_size'].median())
    print('Q1:', df_miss['left_pupil_size'].quantile(0.25))
    print('Q3:', df_miss['left_pupil_size'].quantile(0.75))
    # 检查左眼瞳孔直径分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['left_pupil_size'], df_miss['left_pupil_size'], alternative='two-sided', nan_policy='omit')
    print('左眼瞳孔直径分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 右眼瞳孔直径
    print('-----参照组右眼瞳孔直径的分布统计-----')
    print('中位数:', df_not_miss['right_pupil_size'].median())
    print('Q1:', df_not_miss['right_pupil_size'].quantile(0.25))
    print('Q3:', df_not_miss['right_pupil_size'].quantile(0.75))
    print('------填充组右眼瞳孔直径的分布统计-----')
    print('中位数:', df_miss['right_pupil_size'].median())
    print('Q1:', df_miss['right_pupil_size'].quantile(0.25))
    print('Q3:', df_miss['right_pupil_size'].quantile(0.75))
    # 检查右眼瞳孔直径分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['right_pupil_size'], df_miss['right_pupil_size'], alternative='two-sided', nan_policy='omit')
    print('右眼瞳孔直径分布差异显著:', f'{p_value:.3f}')
    print('校准后的p值:', p_value * 13)
    
    # 统计consciousness分布, value_counts
    print('-----参照组意识ness分布统计-----')
    print(df_not_miss['consciousness'].value_counts())
    print('缺失', df_not_miss['consciousness'].isnull().sum())
    print('------填充组意识ness分布统计-----')
    print(df_miss['consciousness'].value_counts())
    print('缺失', df_miss['consciousness'].isnull().sum())
    
    df_not_miss_num = [7381, 241, 299, 40, 18, 35, 0, 25186]
    df_miss_num = [1157, 256, 3413, 994, 401, 1641, 37, 24110]
    table = np.array([df_not_miss_num, df_miss_num])
    _, p_value, _, _ = chi2_contingency(table, correction=False)
    print('意识ness分布差异显著:', p_value)
    print('校准后的p值:', p_value * 13)
