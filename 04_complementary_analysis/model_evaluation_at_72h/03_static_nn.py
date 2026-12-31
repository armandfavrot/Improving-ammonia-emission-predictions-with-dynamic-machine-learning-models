import argparse
import copy
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch

folder = Path(__file__).resolve().parent
scripts = folder.parents[1] / "02_scripts"
processed_data = scripts / "00_data_preparation/processed_data"
results = folder / "results"

sys.path.append (str(scripts / "03_static_nn/functions"))
from static_nn_module import RegressionNN


continuous_variables = ['ct', 'tan.app', 'app.rate', 'man.dm', 'man.ph', 't.incorp']
for variable in ['air_temp', 'wind.2m', 'rain.rate']:
    continuous_variables += [variable + '_' + str(i) for i in range (1, 7)]

categorical_variables = ['app.mthd', 'incorp', 'man.source']


def prepare_tensors(data, device):

    x_cont = torch.tensor (data[continuous_variables].values, dtype = torch.float32, device = device)
    x_cat = torch.tensor (data[categorical_variables].values, dtype = torch.long, device = device)
    y = torch.tensor (data[['e.cum']].values, dtype = torch.float32, device = device)
    return x_cont, x_cat, y


def predict(model, x_cont, x_cat):

    return model ([x_cont, torch.unbind (x_cat, dim = 1)])


def static_nn_12(data, device):

    start_time = time.time()
    x_cont_train, x_cat_train, y_train = prepare_tensors (data[data['subset'] == 'train'], device)
    x_cont_eval, x_cat_eval, y_eval = prepare_tensors (data[data['subset'] == 'eval'], device)

    torch.manual_seed (1)
    model = RegressionNN (layer_sizes = [27, 512, 256, 128, 64, 32, 16, 1],
                          with_embeddings = True, cat_dims = [5, 3, 2],
                          embeddings_dims = [10, 9, 8]).to(device)

    learning_rate = 0.0001
    num_epochs = 12000
    batch_size = 32
    optimizer = torch.optim.Adam (model.parameters(), lr = learning_rate)
    mae_best = float ('inf')
    best_weights = None

    for epoch in range (1, num_epochs + 1):

        model.train()
        indices = torch.randperm (len(y_train))

        for rows in indices.split (batch_size):

            predictions = predict (model, x_cont_train[rows], x_cat_train[rows])
            loss = torch.mean ((predictions - y_train[rows]) ** 2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            predictions_eval = predict (model, x_cont_eval, x_cat_eval)
            mae = torch.mean (torch.abs (predictions_eval - y_eval)).item()

        if mae < mae_best:
            mae_best = mae
            best_epoch = epoch
            best_weights = copy.deepcopy (model.state_dict())

        if epoch % 1000 == 0:
            print ('Epoch:', epoch, 'Best validation MAE:', mae_best, flush = True)

    if best_weights is None:
        raise ValueError ("No finite validation MAE")

    data_test = data[data['subset'] == 'test']
    x_cont_test, x_cat_test, _ = prepare_tensors (data_test, device)
    df_res = data_test[['pmid', 'ct', 'e.cum']].copy()

    with torch.no_grad():
        # The original comparison notebook tests the last epoch.
        predictions = predict (model, x_cont_test, x_cat_test)
        df_res['prediction_ecum'] = predictions.squeeze(1).cpu().numpy()

        # Keep the best validation checkpoint as a separate sensitivity check.
        model.load_state_dict (best_weights)
        predictions_best = predict (model, x_cont_test, x_cat_test)
        df_res['prediction_best'] = predictions_best.squeeze(1).cpu().numpy()

    df_res['best_epoch'] = best_epoch
    df_res['mae_eval'] = mae_best
    df_res['running_time'] = (time.time() - start_time) / 60

    return df_res


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument ('--sample', type = int, nargs = '+', choices = range(1, 16))
    parser.add_argument ('--device', choices = ['cpu', 'cuda'])
    args = parser.parse_args()

    device = torch.device (args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    print ('Device:', device, flush = True)

    data = pd.read_csv (folder / "data_static_nn.csv")
    results.mkdir (exist_ok = True)

    partitions = {}
    for subset in ['train', 'eval', 'test']:
        with open (processed_data / ('list_' + subset + '_pmids.json')) as f:
            partitions[subset] = json.load (f)

    for k in args.sample or range (1, 16):

        # Use 1-based sample numbers for all files in this analysis.
        filename = results / ('static_nn_12_' + str(k) + '.csv')
        if filename.exists():
            print ('Already completed:', k, flush = True)
            continue

        print ('Static nn 12 - sample', k, flush = True)
        tmp = data.copy()
        tmp['subset'] = ''
        for subset, samples in partitions.items():
            pmids = samples[k - 1]
            rows = tmp['pmid'].isin (pmids)
            assert tmp.loc[rows, 'subset'].eq ('').all()
            assert rows.sum() == len(pmids)
            tmp.loc[rows, 'subset'] = subset

        assert tmp['pmid'].is_unique and tmp['subset'].ne ('').all()
        df_res = static_nn_12 (tmp, device)
        df_res['sample'] = k
        assert torch.isfinite (torch.tensor (df_res[['prediction_ecum', 'prediction_best']].values)).all()

        # Each completed split can be copied to another computer independently.
        tmp_file = filename.with_suffix ('.tmp')
        df_res.to_csv (tmp_file, index = False)
        tmp_file.replace (filename)
        print ('Minutes:', round(df_res['running_time'].iloc[0], 2), flush = True)
