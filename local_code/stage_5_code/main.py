import os
import numpy as np
from matplotlib import pyplot as plt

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
        'hidden_size': 16,
        'weight_decay': 5e-4,
        'epochs': 200,
        'lr': 0.01
    },
    'citeseer': {
        'hidden_size': 16,
        'weight_decay': 5e-4,
        'epochs': 400,
        'lr': 0.0075
    },
    'pubmed': {
        'hidden_size': 16,
        'weight_decay': 5e-4,
        'epochs': 200,
        'lr': 0.01
    }
}


def plot_training_curves(histories, dataset_name, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(7, 4))
    for i, h in enumerate(histories):
        epochs = np.arange(1, len(h['train_loss']) + 1)
        plt.plot(epochs, h['train_loss'], label=f'run {i+1}')
    plt.xlabel('Epoch')
    plt.ylabel('Training Loss')
    plt.title(f'{dataset_name} - Training Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    loss_path = os.path.join(save_dir, f'{dataset_name}_loss_curve.png')
    plt.savefig(loss_path, dpi=150)
    plt.close()
    print(f'Plot saved to {loss_path}')

    plt.figure(figsize=(7, 4))
    for i, h in enumerate(histories):
        epochs = np.arange(1, len(h['val_acc']) + 1)
        plt.plot(epochs, h['val_acc'], label=f'run {i+1}')
    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title(f'{dataset_name} - Validation Accuracy')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    acc_path = os.path.join(save_dir, f'{dataset_name}_val_acc_curve.png')
    plt.savefig(acc_path, dpi=150)
    plt.close()
    print(f'Plot saved to {acc_path}')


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
    DATASETS = ['cora', 'citeseer', 'pubmed']
    RUNS = 1

    print('\n' + '=' * 50)
    print(f'STARTING GCN EXPERIMENTS ({RUNS} runs per dataset)')
    print('=' * 50)

    for ds_name in DATASETS:
        acc_list, prec_list, rec_list, f1_list = [], [], [], []
        histories = []

        print(f'\n************ Dataset ({ds_name.upper()}) start ************')

        for run in range(RUNS):
            setting, method = build_components(ds_name)
            metrics = setting.load_run_save_evaluate()

            acc_list.append(metrics['accuracy'])
            prec_list.append(metrics['precision'])
            rec_list.append(metrics['recall'])
            f1_list.append(metrics['f1'])
            histories.append(method.history)

            print(
                f'Run {run+1} -> '
                f'Acc: {metrics["accuracy"]*100:.2f}%, '
                f'Prec: {metrics["precision"]*100:.2f}%, '
                f'Rec: {metrics["recall"]*100:.2f}%, '
                f'F1: {metrics["f1"]*100:.2f}%'
            )

        plot_training_curves(histories, ds_name, RESULT_FOLDER)

        mean_acc, std_acc = np.mean(acc_list) * 100, np.std(acc_list) * 100
        mean_prec, std_prec = np.mean(prec_list) * 100, np.std(prec_list) * 100
        mean_rec, std_rec = np.mean(rec_list) * 100, np.std(rec_list) * 100
        mean_f1, std_f1 = np.mean(f1_list) * 100, np.std(f1_list) * 100

        print(f'\n>>> {ds_name.upper()} FINAL RESULT:')
        print(f'Accuracy:  {mean_acc:.2f}% ± {std_acc:.2f}%')
        print(f'Precision: {mean_prec:.2f}% ± {std_prec:.2f}%')
        print(f'Recall:    {mean_rec:.2f}% ± {std_rec:.2f}%')
        print(f'F1-Score:  {mean_f1:.2f}% ± {std_f1:.2f}%')
        print(f'************ Dataset ({ds_name.upper()}) end ************\n')