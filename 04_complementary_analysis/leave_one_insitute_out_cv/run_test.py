"""Run a short preview of the four models with a shared 15-minute budget."""

import csv
from collections import Counter
import os
import subprocess
import sys
import time
from pathlib import Path


folder = Path(__file__).resolve().parent


def run_test():

    deadline = time.monotonic() + 15 * 60
    # A new directory prevents the training scripts from reusing earlier predictions.
    output = folder / 'test' / time.strftime ('%Y%m%d_%H%M%S')
    output.mkdir (parents = True)
    env = os.environ.copy()
    env['LOIO_PREVIEW'] = str(output)
    env['OMP_NUM_THREADS'] = '2'
    figure = output / 'results' / 'mae_by_institute.pdf'
    print ('Test directory:', output, flush = True)

    def run(command):
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            raise subprocess.TimeoutExpired (command, 900)

        subprocess.run (command, cwd = folder, env = env, check = True, timeout = remaining - 1)

    completed = []
    try:
        run ([sys.executable, '01_prepare_samples.py'])
        with open (output / 'samples.csv') as file:
            sizes = Counter (row['test_inst'] for row in csv.DictReader (file) if row['subset'] == 'test')

        # Start with small test sets and update the figure after each complete fold.
        institutes = sorted (sizes, key = sizes.get)
        for inst in institutes:
            run (['Rscript', '02_random_forests.R', inst])
            run ([sys.executable, '03_neural_networks.py', '--inst', inst])
            run (['Rscript', '04_results.R', *completed, inst])
            completed.append (inst)
            print ('Completed:', len(completed), '/', len(institutes), figure, flush = True)

    except subprocess.TimeoutExpired:
        print ('15-minute limit reached. Completed institutes:', len(completed))
        if not completed:
            sys.exit ('The first fold did not finish in time to produce a figure.')


if __name__ == '__main__':
    run_test()
