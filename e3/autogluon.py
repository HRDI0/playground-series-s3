from autogluon.tabular import TabularDataset, TabularPredictor
import autogluon.eda.auto as auto
import pandas as pd
import random
import os
import autogluon.core as ag
import numpy as np

import json


train = pd.read_csv('C:/Users/HSM/Desktop/playground-series-s3/e3/custom_train.csv', encoding='utf-8-sig')
test = pd.read_csv('C:/Users/HSM/Desktop/playground-series-s3/e3/custom_train.csv', encoding='utf-8-sig')

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)

seed_everything(69) 

label = 'Attrition'

train_df = train.copy()
test_df = test.copy()

train_data = TabularDataset(train_df)


predictor = TabularPredictor(label=label, 
                             problem_type='binary').fit(
    train_data, 
    presets='best_quality', 
    num_stack_levels=1,
    #num_bag_folds =15,
    num_gpus=1)
    

try:
    leaderboard = predictor.leaderboard(silent = True)                        
    leaderboard.to_csv('C:/Users/HSM/Desktop/playground-series-s3/e3/leaderboard.csv')
    feature_importance = predictor.feature_importance(train_data)
    feature_importance.to_csv('C:/Users/HSM/Desktop/playground-series-s3/e3/feature_importance.csv')

    print(leaderboard)
    print(feature_importance)
    print(predictor.get_model_best())
except:
    pass


model_to_use = predictor.get_model_best()
model_pred = predictor.predict(test_df, model=model_to_use)

sample_submission = pd.read_csv('C:/Users/HSM/Desktop/playground-series-s3/e3/sample_submission.csv')
sample_submission[label] = model_pred.values
sample_submission.to_csv('C:/Users/HSM/Desktop/playground-series-s3/e3/submission_230626_multimodal_origin.csv',index=False)