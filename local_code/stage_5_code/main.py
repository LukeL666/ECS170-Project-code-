import os
import numpy as np
from matplotlib import pyplot as plt
import torch

from local_code.stage_5_code.Dataset_Loader_GCN import Dataset_Loader_GCN
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Evaluate_GCN import Evaluate_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Setting_GCN import Setting_GCN

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
DATA_FOLDER = os.path.join(project_root, 'data/stage_5_data')
RESULT_FOLDER = './result/stage_5_result/'

DATASET_CONFIGS = {
    'cora': {
        'hidden_size': 32, 
        'weight_decay': 5e-4,
        'epochs': 400,
        'lr': 0.01
    },
    'citeseer': {
        'hidden_size': 16,
        'weight_decay': 5e-3, 
        'epochs': 500,
        'lr': 0.001
    },
    'pubmed': {
        'hidden_size': 16,
        'weight_decay': 1e-3,
        'epochs': 200,
        'lr': 0.01
    }
}

def build_components(dataset_name):
    ds = Dataset_Loader_GCN(data_root_path=DATA_FOLDER, dataset_name=dataset_name)
    dummy_data = ds.load()
    in_features = dummy_data['features'].shape[1]
    num_classes = int(dummy_data['labels'].max().item()) + 1
    
    config = DATASET_CONFIGS[dataset_name]
    
    method = Method_GCN(
        mName=f"GCN_{dataset_name}",
        mDescription=f"GCN on {dataset_name}",
        in_features=in_features,
        num_classes=num_classes,
        hidden_size=config['hidden_size'],
        epochs=config['epochs'],
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )
    
    evaluate = Evaluate_GCN()
    result = Result_Saver(rName=f"{dataset_name}_result", folder_path=RESULT_FOLDER)
    setting = Setting_GCN(sName=f"Setting_{dataset_name}", sDescription=f"GCN on {dataset_name}")
    
    setting.prepare(ds, method, result, evaluate)
    return setting, method


if __name__ == '__main__':
    os.makedirs(RESULT_FOLDER, exist_ok=True)
    DATASETS = ['citeseer']
    RUNS = 5

    print('\n' + '='*50)
    print(f'STARTING GCN EXPERIMENTS ({RUNS} runs per dataset)')
    print('='*50)

    for ds_name in DATASETS:
        acc_list = []
        f1_list = []
        
        print(f'\n************ Dataset ({ds_name.upper()}) start ************')
        
        for run in range(RUNS):  
            setting, method = build_components(ds_name)
            
            metrics = setting.load_run_save_evaluate()
            
            acc_list.append(metrics['accuracy'])
            f1_list.append(metrics['f1'])

            print(f'Run {run+1} Result -> Acc: {metrics["accuracy"]*100:.2f}%, F1: {metrics["f1"]*100:.2f}%')

        # Mean and Std calculation
        mean_acc = np.mean(acc_list) * 100
        std_acc = np.std(acc_list) * 100
        mean_f1 = np.mean(f1_list) * 100
        std_f1 = np.std(f1_list) * 100
        
        print(f'\n>>> {ds_name.upper()} FINAL RESULT:')
        print(f'Accuracy: {mean_acc:.2f}% ± {std_acc:.2f}%')
        # print(f'F1-Score: {mean_f1:.2f}% ± {std_f1:.2f}%')
        print(f'************ Dataset ({ds_name.upper()}) end ************\n')

    print("All GCN experiments completed!")