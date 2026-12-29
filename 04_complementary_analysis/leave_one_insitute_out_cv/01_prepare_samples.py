import os
from pathlib import Path

import numpy as np
import pandas as pd


folder = Path(__file__).resolve().parent
processed_data = folder.parents[1] / "02_scripts/00_data_preparation/processed_data"


def prepare_samples(trials, validation_fraction = 0.15, seed = 123):

    samples = []

    for inst in sorted (trials['inst'].unique()):

        sample = trials.copy()
        sample['test_inst'] = inst
        sample['subset'] = 'train'
        sample.loc[sample['inst'] == inst, 'subset'] = 'test'

        # Allocate validation trials proportionally, rounding only the overall total.
        remaining = sample[sample['inst'] != inst]
        sizes = remaining.groupby ('inst').size()
        expected = sizes * validation_fraction
        n_eval = np.floor (expected).astype (int)
        remainder = round (len(remaining) * validation_fraction) - n_eval.sum()
        largest = (expected - n_eval).nlargest (remainder).index
        n_eval.loc[largest] += 1

        # Sample individual trials within each institute, before data augmentation.
        rng = np.random.default_rng (seed + int(inst))
        for institute, group in remaining.groupby ('inst'):
            indices = rng.choice (group.index, size = n_eval[institute], replace = False)
            sample.loc[indices, 'subset'] = 'eval'

        samples.append (sample)

    return pd.concat (samples, ignore_index = True)


if __name__ == '__main__':

    trials = pd.read_csv (processed_data / "data_static_nn_2.csv", usecols = ['pmid', 'inst'])
    trials = trials.sort_values ('pmid').reset_index (drop = True)
    assert trials['pmid'].is_unique and not trials.isna().any().any()

    samples = prepare_samples (trials)
    print (pd.crosstab (samples['test_inst'], samples['subset']))

    output = Path (os.environ.get ("LOIO_PREVIEW", folder))
    filename = output / "samples.csv"
    if filename.exists():
        pd.testing.assert_frame_equal (samples, pd.read_csv (filename), check_dtype = False)
    else:
        samples.to_csv (filename, index = False)
