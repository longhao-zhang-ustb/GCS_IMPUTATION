import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency
import numpy as np

if __name__ == '__main__':
    # 需要填充的生命体征列
    vital_cols = ['temperature','heart_rate', 'breathing', 'Blood_oxygen_saturation', 'Blood_pressure_high', 'Blood_pressure_low', 'Left_pupil_size', 'Right_pupil_size']
    miss_file = r'exp1_code\\exp_data\\20261116_dt_record_18plus_5_miss_del.csv'
    df_miss = pd.read_csv(miss_file)
    # 去掉language_missing列
    df_miss = df_miss.drop(columns=['language_missing'])
    
    # 根据PATIENT_ID分组
    df_miss = df_miss.groupby('PATIENT_ID').agg(
        # 标识列：保留第一个值（每个患者内不变）
        INP_NO=('INP_NO', 'first'),
        Age=('Age', 'first'),
        SEX=('SEX', 'first'),

        # 生命体征：取均值
        temperature=('temperature', 'mean'),
        heart_rate=('heart_rate', 'mean'),
        breathing=('breathing', 'mean'),
        Blood_oxygen_saturation=('Blood_oxygen_saturation', 'mean'),
        Blood_pressure_high=('Blood_pressure_high', 'mean'),
        Blood_pressure_low=('Blood_pressure_low', 'mean'),

        # 意识/评分：取众数
        consciousness=('consciousness', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        eyes=("open_one's_eyes", lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        motion=('motion', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        language=('language', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),

        # 瞳孔大小：取均值
        Left_pupil_size=('Left_pupil_size', 'mean'),
        Right_pupil_size=('Right_pupil_size', 'mean'),
    ).reset_index()
    
    
    not_miss_file = r'exp1_code\\exp_data\\20261116_dt_record_18plus_5_not_miss_del.csv'
    df_not_miss = pd.read_csv(not_miss_file)
    
    df_not_miss = df_not_miss.groupby('PATIENT_ID').agg(
        # 标识列：保留第一个值（每个患者内不变）
        INP_NO=('INP_NO', 'first'),
        Age=('Age', 'first'),
        SEX=('SEX', 'first'),

        # 生命体征：取均值
        temperature=('temperature', 'mean'),
        heart_rate=('heart_rate', 'mean'),
        breathing=('breathing', 'mean'),
        Blood_oxygen_saturation=('Blood_oxygen_saturation', 'mean'),
        Blood_pressure_high=('Blood_pressure_high', 'mean'),
        Blood_pressure_low=('Blood_pressure_low', 'mean'),

        # 意识/评分：取众数
        consciousness=('consciousness', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        eyes=("open_one's_eyes", lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        motion=('motion', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),
        language=('language', lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA),

        # 瞳孔大小：取均值
        Left_pupil_size=('Left_pupil_size', 'mean'),
        Right_pupil_size=('Right_pupil_size', 'mean'),
    ).reset_index()
    
    # 两组患者人数
    print('参照组患者人数:', df_not_miss['PATIENT_ID'].nunique())
    print('填充组患者人数:', df_miss['PATIENT_ID'].nunique())
    
    # 统计年龄分布
    print('-----参照组年龄的分布统计-----')
    print('中位数:', df_not_miss['Age'].median())
    print('Q1:', df_not_miss['Age'].quantile(0.25))
    print('Q3:', df_not_miss['Age'].quantile(0.75))
    print('------填充组年龄的分布统计-----')
    print('中位数:', df_miss['Age'].median())
    print('Q1:', df_miss['Age'].quantile(0.25))
    print('Q3:', df_miss['Age'].quantile(0.75))
    # 检查年龄分布是否差异显著
    p_value = mannwhitneyu(df_not_miss['Age'], df_miss['Age'], alternative='two-sided')
    print('年龄分布差异显著:', p_value)
    
    # 统计性别分布
    print('-----参照组性别分布统计-----')
    print('女:', df_not_miss['SEX'].value_counts()['Female'])
    print('------填充组性别分布统计-----')
    print('女:', df_miss['SEX'].value_counts()['Female'])
    table = np.array([[df_not_miss['SEX'].value_counts()['Male'], df_not_miss['SEX'].value_counts()['Female']],
                      [df_miss['SEX'].value_counts()['Male'], df_miss['SEX'].value_counts()['Female']]])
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
    print('体温分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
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
    print('心率分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    # 统计呼吸频率分布
    print('-----参照组呼吸频率的分布统计-----')
    print('中位数:', df_not_miss['breathing'].median())
    print('Q1:', df_not_miss['breathing'].quantile(0.25))
    print('Q3:', df_not_miss['breathing'].quantile(0.75))
    print('------填充组呼吸频率的分布统计-----')
    print('中位数:', df_miss['breathing'].median())
    print('Q1:', df_miss['breathing'].quantile(0.25))
    print('Q3:', df_miss['breathing'].quantile(0.75))
    # 检查呼吸频率分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['breathing'], df_miss['breathing'], alternative='two-sided', nan_policy='omit')
    print('呼吸频率分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    # 统计血氧饱和度分布
    print('-----参照组血氧饱和度的分布统计-----')
    print('中位数:', df_not_miss['Blood_oxygen_saturation'].median())
    print('Q1:', df_not_miss['Blood_oxygen_saturation'].quantile(0.25))
    print('Q3:', df_not_miss['Blood_oxygen_saturation'].quantile(0.75))
    print('------填充组血氧饱和度的分布统计-----')
    print('中位数:', df_miss['Blood_oxygen_saturation'].median())
    print('Q1:', df_miss['Blood_oxygen_saturation'].quantile(0.25))
    print('Q3:', df_miss['Blood_oxygen_saturation'].quantile(0.75))
    # 检查血氧饱和度分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['Blood_oxygen_saturation'], df_miss['Blood_oxygen_saturation'], alternative='two-sided', nan_policy='omit')
    print('血氧饱和度分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    # 统计收缩压分布
    print('-----参照组收缩压的分布统计-----')
    print('中位数:', df_not_miss['Blood_pressure_high'].median())
    print('Q1:', df_not_miss['Blood_pressure_high'].quantile(0.25))
    print('Q3:', df_not_miss['Blood_pressure_high'].quantile(0.75))
    print('------填充组收缩压的分布统计-----')
    print('中位数:', df_miss['Blood_pressure_high'].median())
    print('Q1:', df_miss['Blood_pressure_high'].quantile(0.25))
    print('Q3:', df_miss['Blood_pressure_high'].quantile(0.75))
    # 检查收缩压分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['Blood_pressure_high'], df_miss['Blood_pressure_high'], alternative='two-sided', nan_policy='omit')
    print('收缩压分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    # 统计舒张压分布
    print('-----参照组舒张压的分布统计-----')
    print('中位数:', df_not_miss['Blood_pressure_low'].median())
    print('Q1:', df_not_miss['Blood_pressure_low'].quantile(0.25))
    print('Q3:', df_not_miss['Blood_pressure_low'].quantile(0.75))
    print('------填充组舒张压的分布统计-----')
    print('中位数:', df_miss['Blood_pressure_low'].median())
    print('Q1:', df_miss['Blood_pressure_low'].quantile(0.25))
    print('Q3:', df_miss['Blood_pressure_low'].quantile(0.75))
    # 检查舒张压分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['Blood_pressure_low'], df_miss['Blood_pressure_low'], alternative='two-sided', nan_policy='omit')
    print('舒张压分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    # 左眼瞳孔直径
    print('-----参照组左眼瞳孔直径的分布统计-----')
    print('中位数:', df_not_miss['Left_pupil_size'].median())
    print('Q1:', df_not_miss['Left_pupil_size'].quantile(0.25))
    print('Q3:', df_not_miss['Left_pupil_size'].quantile(0.75))
    print('------填充组左眼瞳孔直径的分布统计-----')
    print('中位数:', df_miss['Left_pupil_size'].median())
    print('Q1:', df_miss['Left_pupil_size'].quantile(0.25))
    print('Q3:', df_miss['Left_pupil_size'].quantile(0.75))
    # 检查左眼瞳孔直径分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['Left_pupil_size'], df_miss['Left_pupil_size'], alternative='two-sided', nan_policy='omit')
    print('左眼瞳孔直径分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    # 右眼瞳孔直径
    print('-----参照组右眼瞳孔直径的分布统计-----')
    print('中位数:', df_not_miss['Right_pupil_size'].median())
    print('Q1:', df_not_miss['Right_pupil_size'].quantile(0.25))
    print('Q3:', df_not_miss['Right_pupil_size'].quantile(0.75))
    print('------填充组右眼瞳孔直径的分布统计-----')
    print('中位数:', df_miss['Right_pupil_size'].median())
    print('Q1:', df_miss['Right_pupil_size'].quantile(0.25))
    print('Q3:', df_miss['Right_pupil_size'].quantile(0.75))
    # 检查右眼瞳孔直径分布是否差异显著
    _, p_value = mannwhitneyu(df_not_miss['Right_pupil_size'], df_miss['Right_pupil_size'], alternative='two-sided', nan_policy='omit')
    print('右眼瞳孔直径分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
    
    # 统计consciousness分布, value_counts
    print('-----参照组意识ness分布统计-----')
    print(df_not_miss['consciousness'].value_counts())
    print('缺失', df_not_miss['consciousness'].isnull().sum())
    print('------填充组意识ness分布统计-----')
    print(df_miss['consciousness'].value_counts())
    print('缺失', df_miss['consciousness'].isnull().sum())
    # df_not_miss_num = [105, 1, 500, 26, 42, 4, 3, 0, 0, 5, 3, 305, 1, 225, 129, 0, 0, 1, 0, 0, 0]
    # df_miss_num = [15, 0, 178, 10, 73, 13, 3, 0, 0, 15, 5, 209, 1, 86, 94, 0, 0, 8, 0, 5, 3]
    df_not_miss_num = [105, 1, 500, 26, 42, 4, 3, 5, 3, 305, 1, 225, 129, 1, 0, 0]
    df_miss_num = [15, 0, 178, 10, 73, 13, 3, 15, 5, 209, 1, 86, 94, 8, 5, 3]
    table = np.array([df_not_miss_num, df_miss_num])
    _, p_value, _, _ = chi2_contingency(table, correction=False)
    print('意识ness分布差异显著:', p_value)
    print('校准后的p值:', p_value * 12)
