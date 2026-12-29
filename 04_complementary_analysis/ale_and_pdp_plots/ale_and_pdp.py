from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
scripts = folder.parents[1] / "02_scripts"
results = folder / "results"

continuous = ['man.ph', 'man.dm', 'tan.app', 'app.rate', 'air.temp', 'wind.2m', 'rain.rate']
categorical = ['app.mthd', 'incorp', 'man.source']


# Change method, incorporation and delay together. 1000 codes no incorporation.
strategies = {
    'Broadcast': (0, 0, 1000),
    'Shallow incorporation': (0, 1, 0),
    'Deep incorporation': (0, 2, 0),
    'Trailing hose': (1, 0, 1000),
    'Trailing shoe': (3, 0, 1000),
    'Open slot': (2, 0, 1000),
    'Closed slot': (4, 0, 1000)
}

sources = {'Cattle': 1, 'Pig': 0}


def read_data():

    data = pd.read_csv (scripts / "00_data_preparation/processed_data/data_rnn_3.csv")
    data = data[data['interpolation'] == 'no'].sort_values (['pmid', 'ct'])

    # Each trial contributes once, regardless of its duration or number of observations.
    trials = data.groupby ('pmid').first()[continuous + categorical + ['t.incorp']]
    trials['end_time'] = data.groupby ('pmid')['ct'].max()

    for variable in ['air.temp', 'wind.2m', 'rain.rate']:
        total = (data[variable] * data['dt']).groupby (data['pmid']).sum()
        trials[variable] = total / data.groupby ('pmid')['dt'].sum()

    return data, trials


def prepare_ale(trials, variable, n_intervals):

    values = trials[variable]
    if variable == 'rain.rate':
        values = values[values > 0]

    # Repeated values can give identical quantiles. Keep only non-empty intervals.
    intervals, bounds = pd.qcut (values, n_intervals, labels = False,
                                 duplicates = 'drop', retbins = True)

    predictions = []
    for side, offset in [('lower', 0), ('upper', 1)]:

        tmp = trials.loc[values.index].copy()
        tmp['variable'] = variable
        tmp['original'] = values
        tmp['side'] = side
        tmp['interval'] = intervals
        tmp['target'] = bounds[intervals + offset]

        # Apply the same shift or factor to the original and the interpolated profiles.
        if variable == 'air.temp':
            tmp['temp_shift'] = tmp['target'] - values
        elif variable == 'wind.2m':
            tmp['wind_factor'] = tmp['target'] / values
        elif variable == 'rain.rate':
            tmp['rain_factor'] = tmp['target'] / values
        else:
            tmp[variable] = tmp['target']

        predictions.append (tmp)

    return pd.concat (predictions)


def prepare_pdp(trials):

    predictions = []
    for strategy, (method, incorporation, delay) in strategies.items():
        tmp = trials.copy()
        tmp['variable'] = 'strategy'
        tmp['category'] = strategy
        tmp['app.mthd'] = method
        tmp['incorp'] = incorporation
        tmp['t.incorp'] = delay
        predictions.append (tmp)

    for source, code in sources.items():
        tmp = trials.copy()
        tmp['variable'] = 'man.source'
        tmp['category'] = source
        tmp['man.source'] = code
        predictions.append (tmp)

    return pd.concat (predictions)


def prepare_predictions(trials, n_intervals):

    trials = trials.copy()
    trials['temp_shift'] = 0.
    trials['wind_factor'] = 1.
    trials['rain_factor'] = 1.

    observed = trials.copy()
    observed['variable'] = 'observed'
    predictions = [observed]

    for variable in continuous:
        predictions.append (prepare_ale (trials, variable, n_intervals))

    predictions.append (prepare_pdp (trials))
    predictions = pd.concat (predictions).reset_index()
    predictions.index.name = 'id'

    return predictions


def compute_ale(predictions, variable, model):

    data = predictions[predictions['variable'] == variable]
    lower = data[data['side'] == 'lower'].set_index ('pmid')
    upper = data[data['side'] == 'upper'].set_index ('pmid')

    differences = upper[model] - lower[model]
    effects = differences.groupby (lower['interval']).mean()
    counts = lower.groupby ('interval').size()

    # Start at the minimum and accumulate the mean local differences.
    bounds = [lower['target'].min()] + list (upper.groupby ('interval')['target'].first())
    ale = np.insert (effects.cumsum().values, 0, 0.)

    # Center using one contribution per trial, interpolated between adjacent bounds.
    center = np.interp (lower['original'], bounds, ale).mean()

    return pd.DataFrame ({'variable': variable, 'model': model, 'value': bounds,
                          'ale': ale - center, 'n_interval': [0] + list (counts)})


def count_trials(trials):

    # Count observed trials matching each practice, including the incorporation delay.
    practices = trials.groupby (['app.mthd', 'incorp', 't.incorp']).size()
    counts = {name: practices.get (codes, 0) for name, codes in strategies.items()}
    for name, code in sources.items():
        counts[name] = (trials['man.source'] == code).sum()

    return counts


def save_results(predictions, trials):

    from plots import plot_ale, plot_pdp

    models = ['dynamic_rf_2', 'rnn_9_data_a']
    assert np.isfinite (predictions[models]).all().all()
    predictions.to_csv (results / "predictions.csv")

    ale = pd.concat ([compute_ale (predictions, variable, model)
                      for variable in continuous for model in models])
    pdp = predictions.groupby (['variable', 'category'], sort = False)[models].mean().reset_index()

    ale.to_csv (results / "ale.csv", index = False)
    pdp.to_csv (results / "pdp.csv", index = False)
    plot_ale (ale, results)
    plot_pdp (pdp, count_trials (trials), results)


if __name__ == '__main__':

    from predict_rnn import predict_rnn

    results.mkdir (exist_ok = True)
    data, trials = read_data()
    predictions = prepare_predictions (trials, n_intervals = 10)
    print ("Predictions with dynamic rf - 2", flush = True)
    # Exchange trial inputs and predictions with R through two temporary files.
    with TemporaryDirectory() as tmp:
        inputs = Path(tmp) / "prediction_inputs.csv"
        outputs = Path(tmp) / "predictions_rf.csv"
        predictions.to_csv (inputs)
        subprocess.run (['Rscript', 'predict_rf.R', inputs, outputs], cwd = folder, check = True)
        rf = pd.read_csv (outputs, index_col = 'id')

    predictions['dynamic_rf_2'] = rf['dynamic_rf_2']

    print ("Predictions with rnn 9 - data a.", flush = True)
    predictions['rnn_9_data_a'] = predict_rnn (data, predictions, scripts)
    save_results (predictions, trials)
