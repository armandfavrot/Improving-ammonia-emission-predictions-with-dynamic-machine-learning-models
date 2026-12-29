import sys
import numpy as np
import torch


def predict_rnn(data, predictions, scripts):

    sys.path.append (str(scripts / "04_rnn/functions"))
    from rnn_module import AmmoniaRNN

    # Same architecture and predictor order as in 06_predictions_on_scenarios.
    model = AmmoniaRNN(input_size = 13,
                       output_size = 1,
                       hidden_size = 512,
                       num_layers = 1,
                       nonlinearity = "relu",
                       bidirectional = True,
                       mlp = True,
                       with_embeddings = True,
                       cat_dims = [5, 3, 2],
                       embedding_dims = [10, 9, 8])

    filename = scripts / "04_rnn/results/06_predictions_on_scenarios/final_model.pth"
    model.load_state_dict (torch.load (filename, weights_only = True, map_location = "cpu"))
    model.eval()

    continuous = ['ct', 'dt', 'air.temp', 'wind.2m', 'rain.rate', 'tan.app',
                  'app.rate', 'man.dm', 'man.ph', 't.incorp']
    categorical = ['app.mthd', 'incorp', 'man.source']

    # Group sequences of equal length to avoid padding the bidirectional RNN.
    lengths = data.groupby ('pmid').size()
    sequences = predictions['pmid'].map (lengths)
    final_predictions = np.full (len(predictions), np.nan)

    with torch.no_grad():

        for length, trials in predictions.groupby (sequences):

            profiles = data[data['pmid'].isin (trials['pmid'])]

            for start in range (0, len(trials), 256):

                batch = trials.iloc[start:start + 256]
                tmp = batch.reset_index().merge (profiles[['pmid', 'ct', 'dt', 'air.temp', 'wind.2m', 'rain.rate']],
                                                 on = 'pmid', suffixes = ('_mean', ''))
                tmp = tmp.sort_values (['id', 'ct'])

                tmp['air.temp'] = tmp['air.temp'] + tmp['temp_shift']
                tmp['wind.2m'] = tmp['wind.2m'] * tmp['wind_factor']
                tmp['rain.rate'] = tmp['rain.rate'] * tmp['rain_factor']

                # The RNN expects (time, batch, predictors).
                x_cont = torch.tensor (tmp[continuous].values, dtype = torch.float32)
                x_cont = x_cont.view (len(batch), length, len(continuous)).transpose (0, 1)

                x_cat = torch.tensor (tmp[categorical].values, dtype = torch.long)
                x_cat = x_cat.view (len(batch), length, len(categorical)).transpose (0, 1)
                x_cat = torch.unbind (x_cat, dim = 2)

                delta_ecum = model ([x_cont, x_cat])
                final_predictions[batch.index] = delta_ecum.sum (dim = 0).squeeze (-1).numpy()

    return final_predictions
