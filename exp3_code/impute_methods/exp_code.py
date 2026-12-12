import pandas as pd
import math

def rutledge_impute(data, flag):
    gcs_motor = data['motion']
    gcs_eye = data['open_one\'s_eyes']
    gcs_verbal = 2.3976 + (-0.9253) * gcs_motor + (-0.9214) * gcs_eye + 0.2208 * gcs_motor * gcs_motor + 0.2318 * gcs_eye * gcs_eye
    if flag == 'round':
        gcs_verbal = int(round(gcs_verbal))
    elif flag == 'floor':
        gcs_verbal = math.floor(gcs_verbal)
    elif flag == 'ceil':
        gcs_verbal = math.ceil(gcs_verbal)
    # 限定一下范围，1-5之间
    if gcs_verbal < 1:
        gcs_verbal = 1
    if gcs_verbal > 5:
        gcs_verbal = 5
    return gcs_verbal

def paul_impute(data):
    gcs_motor = data['motion']
    gcs_eye = data['open_one\'s_eyes']
    em = gcs_motor + gcs_eye
    if em >= 2 and em <= 6:
        gcs_verbal = 1
    if em == 7:
        gcs_verbal = 2
    if em == 8 or em == 9:
        gcs_verbal = 4
    if em == 10:
        gcs_verbal = 5
    return gcs_verbal

def meredith_impute(data, flag):
    gcs_motor = data['motion']
    gcs_eye = data['open_one\'s_eyes']
    gcs_verbal = -0.3756 + 0.5713 * gcs_motor + 0.4233 * gcs_eye
    if flag == 'round':
        gcs_verbal = int(round(gcs_verbal))
    elif flag == 'floor':
        gcs_verbal = math.floor(gcs_verbal)
    elif flag == 'ceil':
        gcs_verbal = math.ceil(gcs_verbal)
    # 限定一下范围，1-5之间
    if gcs_verbal < 1:
        gcs_verbal = 1
    if gcs_verbal > 5:
        gcs_verbal = 5
    return gcs_verbal

if __name__ == '__main__':
    miss_file = r'exp3_code\\data\\20261116_dt_record_18plus_5_miss_del_impute.csv'
    output_file = r'exp3_code\\data\\20261116_dt_record_18plus_5_miss_del_paper_methods.csv'
    
    miss_df = pd.read_csv(miss_file)
    
    miss_df['language_rutledge_round'] = miss_df.apply(lambda x: rutledge_impute(x, 'round'), axis=1)
    miss_df['language_rutledge_floor'] = miss_df.apply(lambda x: rutledge_impute(x, 'floor'), axis=1)
    miss_df['language_rutledge_ceil'] = miss_df.apply(lambda x: rutledge_impute(x, 'ceil'), axis=1) 
    miss_df['language_paul'] = miss_df.apply(lambda x: paul_impute(x), axis=1)
    miss_df['language_meredith_round'] = miss_df.apply(lambda x: meredith_impute(x, 'round'), axis=1)
    miss_df['language_meredith_floor'] = miss_df.apply(lambda x: meredith_impute(x, 'floor'), axis=1)
    miss_df['language_meredith_ceil'] = miss_df.apply(lambda x: meredith_impute(x, 'ceil'), axis=1)
    
    # 保存miss_df
    miss_df.to_csv(output_file, index=False)
