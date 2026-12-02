"""The diagnostic plots: what each panel shows, and that drawing them is safe.

plot.py was left out of coverage as "not unit-tested", and the RMSE column it
draws was reduced over the wrong axes -- (sample, baseline) rather than
(frequency, time) -- so it plotted a time series against "Sample" and raised
IndexError whenever there were fewer integrations than plotted rows. A single
plotted row raised too, since plt.subplots squeezes a 1 x 3 grid to 1-D.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from tabascal import plot  # noqa: E402


N_SAMPLE, N_BL, N_ANT, N_FREQ, N_TIME = 5, 3, 3, 2, 4


def _complex(rng, shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _pred_truth(n_sample=N_SAMPLE, n_bl=N_BL, n_ant=N_ANT, n_freq=N_FREQ, n_time=N_TIME, seed=0):
    rng = np.random.default_rng(seed)
    pred = {
        "vis_ast": _complex(rng, (n_sample, n_bl, n_freq, n_time)),
        "vis_rfi": _complex(rng, (n_sample, n_bl, n_freq, n_time)),
        "gains": _complex(rng, (n_sample, n_ant, n_freq, n_time)),
    }
    truth = {
        "vis_ast": _complex(rng, (n_bl, n_freq, n_time)),
        "vis_rfi": _complex(rng, (n_bl, n_freq, n_time)),
        "gains": _complex(rng, (n_ant, n_freq, n_time)),
    }
    return pred, truth


@pytest.fixture
def saved(monkeypatch):
    """Every figure the module saves, captured instead of written."""
    figures = {}

    def savefig(fig, path, *args, **kwargs):
        figures[str(path)] = fig

    monkeypatch.setattr(Figure, "savefig", savefig)
    return figures


class TestPerSampleRmse:

    def test_one_error_per_sample_per_row(self):
        pred, truth = _pred_truth()
        rmse = np.asarray(plot.per_sample_rmse(pred["vis_ast"], truth["vis_ast"]))

        assert rmse.shape == (N_SAMPLE, N_BL)
        s, b = 2, 1
        expected = np.sqrt(np.mean(np.abs(pred["vis_ast"][s, b] - truth["vis_ast"][b]) ** 2))
        assert rmse[s, b] == pytest.approx(expected, rel=1e-6)

    def test_an_exact_prediction_has_zero_error(self):
        _, truth = _pred_truth()
        pred = np.broadcast_to(truth["gains"], (N_SAMPLE,) + truth["gains"].shape)

        assert np.all(np.asarray(plot.per_sample_rmse(pred, truth["gains"])) == 0)


class TestPlotPredictions:

    @pytest.mark.parametrize(
        "n_time",
        # Fewer integrations than plotted rows: the old (n_freq, n_time) "RMSE"
        # ran out of columns here.
        [1, N_TIME],
    )
    def test_draws_every_figure(self, saved, tmp_path, n_time):
        pred, truth = _pred_truth(n_time=n_time)
        plot.plot_predictions(
            np.arange(n_time, dtype=float), pred, truth, type="init", run_name="run",
            save_dir=str(tmp_path),
        )

        names = sorted(p.rsplit("/", 1)[-1] for p in saved)
        assert names == [
            "run_init_ast_vis_real_imag.pdf",
            "run_init_gains_amp_phase.pdf",
            "run_init_rfi_vis_amp_phase.pdf",
        ]

    def test_the_rmse_panel_is_each_rows_error_against_sample(self, saved, tmp_path):
        pred, truth = _pred_truth()
        plot.plot_predictions(
            np.arange(N_TIME, dtype=float), pred, truth, type="map", run_name="run",
            save_dir=str(tmp_path),
        )

        (fig,) = [f for p, f in saved.items() if p.endswith("ast_vis_real_imag.pdf")]
        expected = np.asarray(plot.per_sample_rmse(pred["vis_ast"], truth["vis_ast"]))
        axes = np.asarray(fig.axes).reshape(N_BL, 3)
        for i in range(N_BL):
            (line,) = axes[i, 0].get_lines()
            np.testing.assert_allclose(line.get_ydata(), expected[:, i], rtol=1e-6)
            assert axes[i, 0].get_xlabel() == "Sample"

    def test_max_plots_limits_the_rows(self, saved, tmp_path):
        pred, truth = _pred_truth()
        plot.plot_predictions(
            np.arange(N_TIME, dtype=float), pred, truth, run_name="run", max_plots=2,
            save_dir=str(tmp_path),
        )

        for fig in saved.values():
            assert len(fig.axes) == 2 * 3


class TestASingleRow:
    """A 1 x 3 grid is still indexed ax[0, j]."""

    @pytest.mark.parametrize("draw", [plot.plot_complex_real_imag, plot.plot_complex_amp_phase])
    def test_one_param_draws(self, saved, tmp_path, draw):
        pred, truth = _pred_truth(n_bl=1)
        rmse = plot.per_sample_rmse(pred["vis_ast"], truth["vis_ast"])
        draw(
            np.arange(N_TIME, dtype=float), pred["vis_ast"][:, :, 0], truth["vis_ast"][:, 0],
            rmse, "Vis", save_name="one", save_dir=str(tmp_path),
        )

        (fig,) = saved.values()
        assert len(fig.axes) == 3


class TestFiguresAreClosed:

    def test_no_figure_is_left_open(self, saved, tmp_path):
        before = set(plt.get_fignums())
        pred, truth = _pred_truth()
        plot.plot_predictions(
            np.arange(N_TIME, dtype=float), pred, truth, run_name="run", save_dir=str(tmp_path)
        )

        assert set(plt.get_fignums()) == before

    def test_a_failure_while_drawing_still_closes_the_figure(self, monkeypatch, tmp_path):
        def boom(*args, **kwargs):
            raise RuntimeError("draw failed")

        monkeypatch.setattr(plot, "plot_comparison", boom)
        before = set(plt.get_fignums())
        pred, truth = _pred_truth()

        with pytest.raises(RuntimeError, match="draw failed"):
            plot.plot_predictions(
                np.arange(N_TIME, dtype=float), pred, truth, run_name="run",
                save_dir=str(tmp_path),
            )

        assert set(plt.get_fignums()) == before

    def test_a_callers_open_figure_is_left_alone(self, saved, tmp_path):
        mine = plt.figure()
        try:
            trace = {"loss": np.linspace(2.0, 1.0, 3), "time_s": np.arange(3.0)}
            plot.plot_losses(trace, "run", str(tmp_path))

            assert plt.fignum_exists(mine.number)
        finally:
            plt.close(mine)


class TestStyleIsLocal:

    def test_importing_and_plotting_leaves_the_global_style_alone(self, saved, tmp_path):
        font_size = plt.rcParams["font.size"]
        pred, truth = _pred_truth()
        plot.plot_predictions(
            np.arange(N_TIME, dtype=float), pred, truth, run_name="run", save_dir=str(tmp_path)
        )

        assert plt.rcParams["font.size"] == font_size

    def test_the_figures_are_drawn_in_the_module_style(self, saved, tmp_path):
        pred, truth = _pred_truth()
        plot.plot_predictions(
            np.arange(N_TIME, dtype=float), pred, truth, run_name="run", save_dir=str(tmp_path)
        )

        fig = next(iter(saved.values()))
        # axes.labelsize defaults to "medium", i.e. font.size.
        assert fig.axes[0].xaxis.label.get_fontsize() == plot._STYLE["font.size"]


def test_time_units_scale_with_the_span():
    assert plot.time_units(np.array([0.0, 30.0]))[1] == "s"
    assert plot.time_units(np.array([0.0, 120.0]))[1] == "min"
    times, units = plot.time_units(np.array([100.0, 100.0 + 7200.0]))
    assert units == "hr"
    np.testing.assert_allclose(times, [0.0, 2.0])
