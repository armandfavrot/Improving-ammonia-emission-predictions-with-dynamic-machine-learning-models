import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

folder = Path(__file__).resolve().parent
scripts = folder.parents[1] / "02_scripts"
processed_data = scripts / "00_data_preparation/processed_data"
results = folder / "results"

sys.path.insert (0, str(scripts / "04_rnn/functions"))
import functions as mf
from rnn_module import AmmoniaRNN


# Extend the original grid in 04_hidden_size_choice by one size.
hidden_size = 1024
num_epochs = 2000
batch_size = 32
learning_rate = 0.0001
response = "e.cum"


def prepare_sequences(data, pmids, with_embeddings, device):

    tmp = data[data['pmid'].isin(pmids)]
    if set(tmp['pmid']) != set(pmids) or tmp.empty:
        raise ValueError ("Missing trials in the original RNN data")

    # Keep the original order of trials, even when identifiers are not sorted.
    starts = tmp['pmid'] != tmp['pmid'].shift()
    if not tmp.loc[starts, 'pmid'].is_unique:
        raise ValueError ("The observations of each trial must be consecutive")

    sequences = []
    for pmid in tmp['pmid'].unique():
        x = mf.generate_tensors_predictors (tmp, pmid, with_embeddings, device)
        y = mf.generate_tensors_response (tmp, pmid, response, device)
        sequences.append ((x, y))

    return sequences


def fit_model(data, pmids_train, pmids_eval, with_embeddings, device, filename):

    start_time = time.time()
    data_train = prepare_sequences (data, pmids_train, with_embeddings, device)
    data_eval = prepare_sequences (data, pmids_eval, with_embeddings, device)
    x_eval = [x for x, y in data_eval]

    # Match the original validation precision and the order of the input sequences.
    target_eval = torch.tensor (data.loc[data['pmid'].isin(pmids_eval), 'e.cum'].values,
                                dtype = torch.float64, device = device)
    n_eval = len(target_eval)

    if with_embeddings:
        input_size = 13
        cat_dims = [5, 3, 2]
        embedding_dims = [10, 9, 8]
    else:
        input_size = 17
        cat_dims = None
        embedding_dims = None

    torch.manual_seed (1)
    model = AmmoniaRNN (input_size = input_size, output_size = 1, hidden_size = hidden_size,
                        num_layers = 1, nonlinearity = "relu", bidirectional = False,
                        mlp = False, with_embeddings = with_embeddings,
                        cat_dims = cat_dims, embedding_dims = embedding_dims).to(device)

    optimizer = torch.optim.Adam (model.parameters(), lr = learning_rate)
    random.seed (1)
    history = []
    mae_best = float ('inf')

    for epoch in range (1, num_epochs + 1):

        random.shuffle (data_train)
        model.train()
        all_predictions = []
        all_targets = []

        # A mini-batch contains 32 trials, each with its own observation times.
        for start in range (0, len(data_train), batch_size):

            mini_batch = data_train[start:start + batch_size]
            predictions = torch.cat ([model(x) for x, y in mini_batch], dim = 0)
            target_train = torch.cat ([y for x, y in mini_batch], dim = 0)
            loss = torch.sum ((predictions - target_train) ** 2) / len(target_train)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            all_predictions.append (predictions.detach())
            all_targets.append (target_train)

        mae_train = torch.mean (torch.abs (torch.cat(all_predictions) - torch.cat(all_targets))).item()

        model.eval()
        mae_eval = mf.compute_mae_eval (response, x_eval, target_eval, model, n_eval, device)[0]
        if not math.isfinite(mae_train) or not math.isfinite(mae_eval):
            raise ValueError (f"Non-finite MAE for {filename.name} at epoch {epoch}")

        history.append ((epoch, mae_train, mae_eval))
        if mae_eval < mae_best:
            mae_best = mae_eval
            best_epoch = epoch
            torch.save (model.state_dict(), filename.with_suffix ('.pth'))

        if epoch % 100 == 0:
            print (filename.name, epoch, mae_best, flush = True)

    df_history = pd.DataFrame (history, columns = ['epoch', 'mae_train', 'mae_eval'])
    df_history.to_csv (filename.with_suffix ('.csv'), index = False)
    running_time = (time.time() - start_time) / 60

    return mae_best, best_epoch, running_time


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument ('--sample', type = int, nargs = '+', choices = range(15))
    parser.add_argument ('--model', type = int, choices = [7, 8])
    parser.add_argument ('--device', choices = ['cpu', 'cuda'])
    args = parser.parse_args()

    device = torch.device (args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    print ('Device:', device, flush = True)

    with open (processed_data / "list_train_pmids.json") as f:
        list_train_pmids = json.load (f)
    with open (processed_data / "list_eval_pmids.json") as f:
        list_eval_pmids = json.load (f)

    results.mkdir (exist_ok = True)
    checkpoints = folder / "checkpoints"
    checkpoints.mkdir (exist_ok = True)

    # Grid indices 11 and 12 follow indices 1 to 10 from the original notebook.
    # Architecture numbers 7 and 8 refer to Table A6 in the manuscript.
    models = {7: (11, True, "data_rnn_2.csv"), 8: (12, False, "data_rnn_1.csv")}

    for rnn, (model_index, with_embeddings, file) in models.items():

        if args.model and args.model != rnn:
            continue

        data = pd.read_csv (processed_data / file)
        for h in args.sample or range (15):

            name = f"rnn_{rnn}_sample_{h}"
            output = results / (name + ".csv")
            if output.exists():
                print ('Already completed:', name, flush = True)
                continue

            print ('Training:', name, flush = True)
            pmids_train = list_train_pmids[h]
            pmids_eval = list_eval_pmids[h]
            if not set(pmids_train).isdisjoint(pmids_eval):
                raise ValueError ("Overlapping training and validation trials")

            mae_best, best_epoch, running_time = fit_model (data, pmids_train, pmids_eval,
                                                            with_embeddings, device, checkpoints / name)

            df_res = pd.DataFrame (dict (model = model_index, hidden_size = hidden_size,
                                         with_embeddings = with_embeddings, min_mae_eval = mae_best,
                                         sample = h, running_time = running_time,
                                         best_epoch = best_epoch), index = [0])

            # Mark a run as complete only after writing its checkpoint and history.
            tmp_file = output.with_suffix ('.tmp')
            df_res.to_csv (tmp_file, index = False)
            tmp_file.replace (output)
            print (name, 'Best epoch:', best_epoch, 'MAE:', mae_best,
                   'Minutes:', round(running_time, 2), flush = True)
