import argparse
import os
import h5py
import pandas as pd
import numpy as np
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import torch
from tqdm import tqdm

from TITAN.titan.utils import get_eval_metrics, seed_torch

def read_h5_files(feats_path, dataset):
    feats=[]
    labels=[]
    missings=[]
    for _, row in dataset.iterrows():
        if os.path.isfile(os.path.join(feats_path,str(row.iloc[0])+'.h5')):
            with h5py.File(os.path.join(feats_path,str(row.iloc[0])+'.h5'), "r") as f:
                try:
                    assert f['feats']
                    feats.append(np.array(f['feats']))
                    labels.append(row.iloc[1])
                except:
                    missings.append(row.iloc[0])
        else:
            missings.append(row.iloc[0])
            
    if len(dataset) > 0:
        feats = np.concatenate(feats, axis=0)

    print(f'Missing slides: {missings}')

    return feats, labels, missings

def train_and_evaluate_logistic_regression_with_val(train_data, train_labels, val_data, val_labels, test_data, test_labels, log_spaced_values=None, w_loss=True, max_iter=500):
    seed_torch(torch.device('cpu'), 0)
    
    # Logarithmically spaced values for regularization
    if log_spaced_values is None:
        log_spaced_values = np.logspace(np.log10(10e-6), np.log10(10e5), num=45)
    
    # loop over log_spaced_values to find the best C
    best_score = -float('inf')
    best_C = None
    logistic_reg_final = None
    weighted_loss = 'balanced' if w_loss else None
    # weighted_loss = {0: 0.5, 1: 5.0}
    for log2_coeff in tqdm(log_spaced_values, desc="Finding best C"):
        # suppress convergence warnings
        import warnings
        warnings.filterwarnings("ignore")
        
        logistic_reg = LogisticRegression(
            C=1/log2_coeff,
            fit_intercept=True,
            class_weight=weighted_loss,
            max_iter=max_iter,
            random_state=0,
            solver="lbfgs",
        )
        logistic_reg.fit(train_data, train_labels)
        
        # predict on val set
        val_loss = log_loss(val_labels, logistic_reg.predict_proba(val_data))
        score = -val_loss
        
        # score on val set
        if score > best_score:
            best_score = score
            best_C = log2_coeff
            logistic_reg_final = logistic_reg
    print(f"Best C: {best_C}")
    
    eval_metrics = {}
    outputs = {}
    if len(test_data) > 0:
        # Evaluate the model on the test data    
        test_preds = logistic_reg_final.predict(test_data)
        
        num_classes = len(np.unique(train_labels))
        if num_classes == 2:
            test_probs = logistic_reg_final.predict_proba(test_data)[:, 1]
            roc_kwargs = {}
        else:
            test_probs = logistic_reg_final.predict_proba(test_data)
            roc_kwargs = {'multi_class': 'ovo', 'average': 'macro'}

        eval_metrics = get_eval_metrics(test_labels, test_preds, test_probs, roc_kwargs=roc_kwargs)
        
        outputs = {
            "targets": test_labels,
            "preds": test_preds,
            "probs": test_probs,
        }
        
    return eval_metrics, outputs, logistic_reg_final

def get_splits(args, info, fold):

    df = pd.read_csv('{}/splits_{}.csv'.format(args.split_dir, fold))
    train_ids, val_ids, test_ids = (df.train, df.val, df.test)
    train_dataset = train_ids.to_frame().merge(info, left_on = 'train', right_on = 'slide_id').iloc[:,1:]
    val_dataset = val_ids.to_frame().merge(info, left_on = 'val', right_on = 'slide_id').iloc[:,1:]
    test_dataset = pd.DataFrame()
    if not test_ids.isna().all():
        test_dataset = test_ids.to_frame().merge(info, left_on = 'test', right_on = 'slide_id').iloc[:,1:]

    datasets=[]
    for dataset in train_dataset, val_dataset, test_dataset:
        feats, labels, missings = read_h5_files(args.feats_path,dataset)
        datasets.append((feats, np.array(labels)))
    if len(test_dataset)>0:
        test_ids = [t for t in test_dataset.slide_id.values if t not in missings]

    return datasets, test_ids
        
def train(datasets, args):

    (train_data, train_labels), (val_data, val_labels), (test_data, test_labels) = datasets
    log_spaced_values = np.logspace(np.log10(10e-2), np.log10(10e2), num=45)
    results, outputs, model = train_and_evaluate_logistic_regression_with_val(train_data, train_labels, val_data, val_labels, test_data, test_labels,
                                                                              log_spaced_values=log_spaced_values, w_loss=args.weighted_loss)
    for key, value in results.items():
        print(f"{key.split('/')[-1]: <12}: {value:.4f}")

    return results, outputs, model

def deploy(info, args, fold):
    feats, labels, missings = read_h5_files(args.feats_path, info)
    labels = np.array(labels)
    test_ids = np.array([t for t in info.slide_id.values if t not in missings])
    # load the classifier
    with open(os.path.join(args.exp_dir,f'fold_{fold}','checkpoint.pkl'), 'rb') as f:
        model = pickle.load(f)

    test_preds = model.predict(feats)
    
    num_classes = len(np.unique(labels))
    if num_classes <= 2:
        test_probs = model.predict_proba(feats)[:, 1]
        roc_kwargs = {}
    else:
        test_probs = model.predict_proba(feats)
        roc_kwargs = {'multi_class': 'ovo', 'average': 'macro'}

    eval_metrics = get_eval_metrics(labels, test_preds, test_probs, roc_kwargs=roc_kwargs)
    
    outputs = {
        "targets": labels,
        "preds": test_preds,
        "probs": test_probs,
        "slide_id": test_ids
    }
    
    return eval_metrics, outputs

def save_results(results, output, label, fold, model=None):
    
    os.makedirs(os.path.join(output,f'fold_{fold}'), exist_ok=True)
    if 'targets' in results:
        results[label] = results.pop('targets')
        results.update({label+'_0': 1-results['probs']})
        results[label+'_1'] = results.pop('probs')
        results.pop('preds')
        pd.DataFrame.from_dict(results).to_csv(os.path.join(output,f'fold_{fold}','patient-preds.csv'), index=False)
    if model != None:
        with open(os.path.join(output,f'fold_{fold}','checkpoint.pkl'), 'wb') as f:
            pickle.dump(model, f)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Configurations for WSI Training')
    parser.add_argument('csv_path', type=str, help='CSV info directory')
    parser.add_argument('feats_path', type=str, help='path to folder where feature embeddings are stored')
    parser.add_argument('output_dir', type=str, help='where to save results')
    parser.add_argument('--split_dir', type=str, help='manually specify the set of splits to use for training')
    parser.add_argument('--exp_dir', type=str, help='directoy to experiment where models for deploy are stored. If ommited, same as "output_dir"')
    parser.add_argument('--stage', type=str, default='train', help='set to train or deploy')
    parser.add_argument('--k', type=int, default=5, help='number of folds (default: 5)')
    parser.add_argument('--weighted_loss', action="store_true", default=False, help='use weigthed loss')
    parser.add_argument('--seed', type=int, default=1, help='random seed for reproducible experiment (default: 1)')
    parser.add_argument('--label', type=str, default='BRCA', help='outcome label')
    args = parser.parse_args()

    args.exp_dir = args.output_dir if args.exp_dir is None else args.exp_dir
    if args.stage == 'train' and args.split_dir is None:
        raise ValueError('Please specify a path for training splits when --stage=train')
    if args.stage == 'deploy':
        args.output_dir = os.path.join(args.output_dir, 'deploy')
    
    folds = np.arange(0, args.k)
    info = pd.read_csv(args.csv_path)
    info = info[['slide_id', args.label]]
    summary={'folds': [], 'test_auc': [], 'test_acc': []}
    final_model = None
    for i in folds:
        if args.stage=='train':
            splits, test_ids = get_splits(args, info, i)
            metrics, preds, final_model = train(splits, args)
            preds.update({'slide_id': test_ids})
        elif args.stage=='deploy':
            metrics, preds = deploy(info, args, i)
        else:
            raise ValueError(f'Given stage {args.stage} is not valid. Please specify the stage either train or deploy')
        if len(metrics) > 0:
            summary['folds'].append(i)
            summary['test_auc'].append(metrics['/auroc'])
            summary['test_acc'].append(metrics['/acc'])
        save_results(preds, args.output_dir, args.label, i, model=final_model)
    pd.DataFrame.from_dict(summary).to_csv(os.path.join(args.output_dir, 'summary.csv'))
