import argparse
import os
import random
import sys
from pathlib import Path

import pandas as pd
import torch

folder = Path(__file__).resolve().parent
scripts = folder.parents[1] / "02_scripts"
processed_data = scripts / "00_data_preparation/processed_data"
output_folder = Path (os.environ.get ("LOIO_PREVIEW", folder))
preview = output_folder != folder
results = output_folder / "results"

sys.path.append (str(scripts / "03_static_nn/functions"))
sys.path.append (str(scripts / "04_rnn/functions"))
from static_nn_module import RegressionNN
from rnn_module import AmmoniaRNN

device = torch.device ("cuda:0" if torch.cuda.is_available() else "cpu")
batch_size = 32
learning_rate = 0.0001

categorical = ['app.mthd', 'incorp', 'man.source']


def prepare_static_nn(data):

    continuous = ['ct', 'tan.app', 'app.rate', 'man.dm', 'man.ph', 't.incorp']
    for variable in ['air_temp', 'wind.2m', 'rain.rate']:
        continuous += [variable + '_' + str(i) for i in range (1, 7)]

    x_cont = torch.tensor (data[continuous].values, dtype = torch.float32, device = device)
    x_cat = torch.tensor (data[categorical].values, dtype = torch.long, device = device)
    y = torch.tensor (data['e.cum'].values, dtype = torch.float32, device = device)
    return x_cont, x_cat, y


def prepare_sequence(group):

    continuous = ['ct', 'dt', 'air.temp', 'wind.2m', 'rain.rate', 'tan.app',
                  'app.rate', 'man.dm', 'man.ph', 't.incorp']

    x_cont = torch.tensor (group[continuous].values, dtype = torch.float32, device = device)
    x_cat = torch.tensor (group[categorical].values, dtype = torch.long, device = device)
    y = torch.tensor (group['delta_e.cum'].values, dtype = torch.float32, device = device)
    return x_cont, x_cat, y


def prepare_rnn(data):

    # Keep the original pmid to assign all versions of a trial to the same subset.
    data = data.copy()
    data['sequence'] = data['pmid'].astype (str)
    interpolated = data['interpolation'] == 'yes'
    data.loc[interpolated, 'sequence'] += '_' + data.loc[interpolated, 'dt'].astype (str)
    data = data.sort_values (['sequence', 'ct'])

    sequences = []
    for _, group in data.groupby ('sequence', sort = False):
        sequences.append (prepare_sequence (group))

    return sequences


def group_by_length(sequences):

    # The RNN is bidirectional. Batch sequences of equal length to avoid padding.
    groups = {}
    for sequence in sequences:
        length = len(sequence[2])
        groups.setdefault (length, []).append (sequence)

    batches = []
    for group in groups.values():
        x_cont, x_cat, y = zip (*group)
        batches.append ((torch.stack (x_cont, dim = 1), torch.stack (x_cat, dim = 1),
                         torch.stack (y, dim = 1)))

    return batches


def predict(model, x_cont, x_cat):

    x = [x_cont, torch.unbind (x_cat, dim = -1)]
    return model (x).squeeze (-1)


def train_static_nn(model, optimizer, data_train):

    x_cont, x_cat, y = data_train
    indices = torch.randperm (len(y))

    for rows in indices.split (batch_size):

        predictions = predict (model, x_cont[rows], x_cat[rows])
        loss = torch.mean ((predictions - y[rows]) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def train_rnn(model, optimizer, data_train):

    # Shuffle sequences, then compute one MSE over all intervals in each mini-batch.
    indices = random.sample (range(len(data_train)), len(data_train))

    for start in range (0, len(indices), batch_size):

        sequences = [data_train[i] for i in indices[start:start + batch_size]]
        n_obs = sum (len(sequence[2]) for sequence in sequences)
        optimizer.zero_grad()

        for x_cont, x_cat, y in group_by_length (sequences):
            predictions = predict (model, x_cont, x_cat)
            loss = torch.sum ((predictions - y) ** 2) / n_obs
            loss.backward()

        optimizer.step()


def train_model(model, train_epoch, data_train, batches_eval, num_epochs, filename):

    if preview:
        num_epochs = 10 if train_epoch == train_static_nn else 2
        print ('Preview epochs:', num_epochs, flush = True)

    optimizer = torch.optim.Adam (model.parameters(), lr = learning_rate)
    n_eval = sum (y.numel() for _, _, y in batches_eval)
    mae_best = float ('inf')
    history = []

    for epoch in range (1, num_epochs + 1):

        model.train()
        train_epoch (model, optimizer, data_train)

        model.eval()
        with torch.no_grad():
            errors = []
            for x_cont, x_cat, y in batches_eval:
                predictions = predict (model, x_cont, x_cat)
                errors.append (torch.abs (predictions - y).sum())

            mae = (sum(errors) / n_eval).item()
            history.append (mae)

        if mae < mae_best:
            mae_best = mae
            best_epoch = epoch
            torch.save (model.state_dict(), filename.with_suffix ('.pth'))

        if epoch % 100 == 0:
            print (filename.name, epoch, mae_best, flush = True)

    pd.DataFrame ({'epoch': range(1, num_epochs + 1), 'mae_eval': history}).to_csv (
        filename.with_suffix ('.csv'), index = False)

    # Always reload the best validation checkpoint before testing.
    model.load_state_dict (torch.load (filename.with_suffix ('.pth'), map_location = device,
                                       weights_only = True))
    model.eval()
    return best_epoch, mae_best


def static_nn_12(data, filename):

    model = RegressionNN (layer_sizes = [27, 512, 256, 128, 64, 32, 16, 1],
                          with_embeddings = True, cat_dims = [5, 3, 2],
                          embeddings_dims = [10, 9, 8]).to(device)

    data_train = prepare_static_nn (data[data['subset'] == 'train'])
    data_eval = prepare_static_nn (data[data['subset'] == 'eval'])
    best_epoch, mae_best = train_model (model, train_static_nn, data_train, [data_eval], 12000, filename)

    data_test = data[data['subset'] == 'test']
    x_cont, x_cat, _ = prepare_static_nn (data_test)
    df_res = data_test[['inst', 'pmid', 'ct', 'e.cum']].copy()
    with torch.no_grad():
        df_res['prediction_ecum'] = predict (model, x_cont, x_cat).cpu().numpy()

    return df_res, best_epoch, mae_best


@torch.no_grad()
def predict_rnn_test(model, data_test):

    # Keep predictions attached to their trial even when pmids have different lengths.
    predictions = []
    for _, trial in data_test.sort_values (['pmid', 'ct']).groupby ('pmid', sort = False):
        x_cont, x_cat, _ = prepare_sequence (trial)
        tmp = trial[['inst', 'pmid', 'ct', 'e.cum']].copy()
        tmp['prediction_delta_ecum'] = predict (model, x_cont, x_cat).cpu().numpy()
        tmp['prediction_ecum'] = tmp['prediction_delta_ecum'].cumsum()
        predictions.append (tmp)

    return pd.concat (predictions, ignore_index = True)


def rnn_9_data_a(data, filename):

    model = AmmoniaRNN (input_size = 13, output_size = 1, hidden_size = 512,
                        num_layers = 1, nonlinearity = "relu", bidirectional = True,
                        mlp = True, with_embeddings = True, cat_dims = [5, 3, 2],
                        embedding_dims = [10, 9, 8]).to(device)

    data_train = prepare_rnn (data[data['subset'] == 'train'])
    data_eval = prepare_rnn (data[data['subset'] == 'eval'])
    best_epoch, mae_best = train_model (model, train_rnn, data_train, group_by_length (data_eval),
                                        2000, filename)

    # Only use the original time sequences for the held-out institute.
    data_test = data[(data['subset'] == 'test') & (data['interpolation'] == 'no')]
    df_res = predict_rnn_test (model, data_test)

    return df_res, best_epoch, mae_best


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument ('--model', choices = ['static_nn_12', 'rnn_9_data_a'])
    parser.add_argument ('--inst', type = int, nargs = '+')
    args = parser.parse_args()

    print ('Device:', device, flush = True)
    samples = pd.read_csv (output_folder / "samples.csv")
    institutes = args.inst or sorted (samples['test_inst'].unique())
    if not set(institutes).issubset (samples['test_inst']):
        parser.error ('Unknown institute')

    results.mkdir (exist_ok = True)
    checkpoints = output_folder / "checkpoints"
    checkpoints.mkdir (exist_ok = True)

    models = {'static_nn_12': (static_nn_12, "data_static_nn_2.csv"),
              'rnn_9_data_a': (rnn_9_data_a, "data_rnn_3.csv")}

    for name, (fit_model, file) in models.items():

        if args.model and args.model != name:
            continue

        data = pd.read_csv (processed_data / file)
        for inst in institutes:

            filename = name + '_' + str(inst)
            output = results / (filename + '.csv')
            if output.exists():
                print ('Already completed:', filename, flush = True)
                continue

            print ('Test institute:', inst, name, flush = True)
            sample_i = samples[samples['test_inst'] == inst]
            pmids_test = set (sample_i.loc[sample_i['subset'] == 'test', 'pmid'])
            assert pmids_test == set (data.loc[data['inst'] == inst, 'pmid'])
            assert set(sample_i['pmid']) == set(data['pmid'])
            tmp = data.merge (sample_i[['pmid', 'subset']], on = 'pmid', validate = 'many_to_one')

            if preview:
                # Limit preparation and training time, keeping complete test trials.
                for subset, size in [('train', 64), ('eval', 12)]:
                    trials = sample_i.loc[sample_i['subset'] == subset, 'pmid']
                    selected = trials.sample (n = min(size, len(trials)), random_state = 1)
                    tmp = tmp[(tmp['subset'] != subset) | tmp['pmid'].isin (selected)]

            torch.manual_seed (1)
            random.seed (1)
            df_res, best_epoch, mae_best = fit_model (tmp, checkpoints / filename)
            df_res['best_epoch'] = best_epoch
            df_res['mae_eval'] = mae_best
            assert set(df_res['pmid']) == pmids_test
            assert torch.isfinite (torch.tensor (df_res['prediction_ecum'].values)).all()

            # Publish the completed fold only after all predictions have been written.
            tmp_file = output.with_suffix ('.tmp')
            df_res.to_csv (tmp_file, index = False)
            tmp_file.replace (output)
