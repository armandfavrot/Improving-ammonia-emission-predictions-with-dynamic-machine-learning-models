import matplotlib.pyplot as plt
import numpy as np

models = {'dynamic_rf_2': 'dynamic rf - 2', 'rnn_9_data_a': 'rnn 9 - data a.'}
colors = ['#15638a', '#b64b24']


def plot_ale(ale, results):

    labels = {'man.ph': 'Manure pH',
              'man.dm': 'Dry matter (%)',
              'tan.app': 'TAN application rate (kg N/ha)',
              'app.rate': 'Application rate (t/ha or m³/ha)',
              'air.temp': 'Mean air temperature (°C)',
              'wind.2m': 'Mean wind speed (m/s)',
              'rain.rate': 'Mean rainfall rate (mm/h)'}

    fig = plt.figure (figsize = (9, 12), layout = 'constrained')
    panels = fig.add_gridspec (4, 2)

    for panel, variable in enumerate (labels):

        grid = panels[panel // 2, panel % 2].subgridspec (2, 1, height_ratios = [4, 1])
        ax = fig.add_subplot (grid[0])
        hist = fig.add_subplot (grid[1], sharex = ax)
        tmp = ale[ale['variable'] == variable]

        ax.axhline (0, color = '0.55', linestyle = '--', linewidth = 0.8)

        for model, color in zip (models, colors):
            curve = tmp[tmp['model'] == model]
            ax.plot (curve['value'], curve['ale'], 'o-', color = color, markersize = 4,
                     label = models[model])

        # Both models use the same intervals. Each count belongs to the upper bound.
        distribution = tmp[tmp['model'] == 'dynamic_rf_2']
        bounds = distribution['value'].to_numpy()
        counts = distribution['n_interval'].to_numpy()[1:]
        hist.bar (bounds[:-1], counts, width = np.diff (bounds), align = 'edge',
                  color = '#a1d6b8', edgecolor = 'white', linewidth = 0.7)
        hist.set_ylabel ('Trials', fontsize = 9)
        hist.set_xlabel (labels[variable])
        ax.tick_params (axis = 'x', labelsize = 9)
        hist.tick_params (labelsize = 9)
        ax.set_title (labels[variable].split (' (')[0] + f" (n = {counts.sum()})", fontsize = 11)
        ax.grid (color = '0.92', linewidth = 0.6)
        ax.set_axisbelow (True)

        if panel == 0:
            handles, names = ax.get_legend_handles_labels()

    legend = fig.add_subplot (panels[3, 1])
    legend.axis ('off')
    legend.legend (handles, names, loc = 'center', frameon = False)
    fig.supylabel ('Accumulated local effect on final cumulative NH₃ emissions (kg N/ha)')
    fig.savefig (results / "ale.pdf")
    plt.close (fig)


def plot_pdp(pdp, counts, results):

    fig, axes = plt.subplots (2, 1, figsize = (8.5, 6), height_ratios = [7, 2],
                              sharex = True, layout = 'constrained')

    for ax, variable in zip (axes, ['strategy', 'man.source']):

        tmp = pdp[pdp['variable'] == variable]
        positions = np.arange (len(tmp))

        for model, color, offset in zip (models, colors, [-0.19, 0.19]):
            ax.barh (positions + offset, tmp[model], height = 0.34, color = color, label = models[model])

        labels = [f"{category} ({counts[category]})" for category in tmp['category']]
        ax.set_yticks (positions, labels)
        ax.set_ylim (len(tmp) - 0.5, -0.5)
        ax.grid (axis = 'x', color = '0.9')
        ax.set_axisbelow (True)
        ax.spines[['top', 'right']].set_visible (False)

    axes[0].set_title ('Application method and immediate incorporation', loc = 'left')
    axes[1].set_title ('Manure source', loc = 'left')
    axes[1].set_xlabel ('Mean predicted final cumulative NH₃ emissions (kg N/ha)')
    axes[0].legend (loc = 'lower center', bbox_to_anchor = (0.5, 1.08), ncol = 2, frameon = False)
    fig.savefig (results / "pdp.pdf")
    plt.close (fig)
