"""Work only process 0 does goes through fail_together, so its failure ends every rank.

Each step the runner gates to process 0 -- the run's records, the orbits it
saves, the log it opens, the plots it draws -- can fail there alone. Raised
past the next collective, that leaves the workers waiting in it, or in the
end-of-run barrier, until the coordinator times out. These pin that each such
step reports its outcome through ``fail_together``, which every process
reaches, rather than being skipped or raised on one rank.
"""

from types import SimpleNamespace

import jax
import numpy as np
import pytest

from tabascal import distributed as dist
from tests.test_seeds import loaded


@pytest.fixture
def impl():
    from tabascal.scripts import _run_tabascal_impl

    return _run_tabascal_impl


def _stub_run(impl, monkeypatch, tmp_path, *, plots=True, optimise=True):
    """The runner with its model and outputs stubbed; every rank-0 step is a spy."""
    config = loaded(tmp_path, seed=1)
    config.plots.init = plots
    config.plots.opt = plots
    config.plots.losses = plots
    config.plots.prior = False
    if not optimise:
        config.opt.max_iter = 0

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    trace_path = tmp_path / "trace.npz"
    np.savez(trace_path, loss=np.array([2.0, 1.0]), time_s=np.array([0.0, 1.0]))
    paths = SimpleNamespace(
        **dict.fromkeys(["name", "f_name", "ms_path", "plot_dir", "map_path",
                         "init_pred_path", "used_orbits_path"]),
        log_path=str(tmp_path / "log.txt"),
        run_dir=str(run_dir),
    )
    model = SimpleNamespace(
        prob_model=None, init_params={"x": jax.numpy.zeros(3)}, state={}, constants={},
    )
    ran = []

    def step(name):
        return lambda *a, **k: ran.append(name)

    stubs = {
        **dict.fromkeys(
            ["_print_run_header", "_record_resolved_settings", "_print_model_summary",
             "write_results_xds", "write_ms_if_enabled"],
            lambda *a, **k: None,
        ),
        "jitter_init": lambda params, *a, **k: params,
        "_resolve_paths": lambda *a, **k: paths,
        "build_model": lambda *a: (
            SimpleNamespace(vis_obs=None, n_rfi=1, n_rfi_real=1, config=config), model
        ),
        "save_orbits_for_reuse": step("orbits"),
        "load_truth": lambda *a: {},
        "init_predict": lambda *a, **k: {},
        "nlog_like_and_post": lambda *a, **k: (0.0, 0.0),
        "run_opt": lambda *a, **k: ({}, [4.0, 2.0], {}, None),
        "run_trace_path": lambda *a: str(trace_path),
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(impl, name, stub)
    monkeypatch.setattr("tabascal.plot.plot_init", step("plot_init"))
    monkeypatch.setattr("tabascal.plot.plot_opt", step("plot_opt"))
    monkeypatch.setattr("tabascal.plot.plot_losses", step("plot_losses"))
    return config, ran


def _spy_fail_together(impl, monkeypatch):
    """Record each fail_together call's ``what``, still doing what it really does."""
    seen = []
    real = impl.fail_together

    def spy(failure, what):
        seen.append((what, failure))
        return real(failure, what)

    monkeypatch.setattr(impl, "fail_together", spy)
    return seen


class TestEveryRankZeroStepMeetsTheOthers:

    def test_each_step_goes_through_fail_together(self, impl, monkeypatch, tmp_path):
        config, ran = _stub_run(impl, monkeypatch, tmp_path)
        seen = _spy_fail_together(impl, monkeypatch)

        impl.tabascal_subtraction(config, out_dir=None, log=True)

        assert ran == ["orbits", "plot_init", "plot_opt", "plot_losses"]
        whats = [what for what, _ in seen]
        for step in ("open the run log", "save the orbits used",
                     "plot the initial predictions", "plot the optimised predictions",
                     "plot the loss trace"):
            assert step in whats
        assert all(failure is None for _, failure in seen)

    def test_disabled_plots_are_not_collectives_either(self, impl, monkeypatch, tmp_path):
        """Every rank reads the same config, so skipping them is skipped everywhere."""
        config, ran = _stub_run(impl, monkeypatch, tmp_path, plots=False)
        seen = _spy_fail_together(impl, monkeypatch)

        impl.tabascal_subtraction(config, out_dir=None, log=False)

        assert ran == ["orbits"]
        assert not [what for what, _ in seen if what.startswith("plot")]

    @pytest.mark.parametrize("failing", ["orbits", "plot_init", "plot_opt", "plot_losses"])
    def test_a_failure_on_process_0_is_handed_to_fail_together(
        self, impl, monkeypatch, tmp_path, failing
    ):
        config, ran = _stub_run(impl, monkeypatch, tmp_path)

        def boom(*a, **k):
            raise OSError(f"{failing} failed")

        if failing == "orbits":
            monkeypatch.setattr(impl, "save_orbits_for_reuse", boom)
        else:
            monkeypatch.setattr(f"tabascal.plot.{failing}", boom)
        seen = _spy_fail_together(impl, monkeypatch)

        with pytest.raises(OSError, match=f"{failing} failed"):
            impl.tabascal_subtraction(config, out_dir=None, log=False)

        assert [type(f) for _, f in seen if f is not None] == [OSError]


class TestWorkers:

    def test_a_worker_leaves_when_process_0_failed_a_plot(self, impl, monkeypatch, tmp_path):
        """The worker had nothing to fail on itself; the broadcast is what stops it."""
        config, ran = _stub_run(impl, monkeypatch, tmp_path)
        monkeypatch.setattr(impl, "is_process_0", lambda: False)
        monkeypatch.setattr(dist.jax, "process_count", lambda: 2)

        from jax.experimental import multihost_utils

        def broadcast(value):
            # Process 0 reports a failure at the first plot and nowhere else.
            return np.array([int(broadcast.at_plot)], dtype=np.int32)

        broadcast.at_plot = False
        real_on_process_0 = impl._on_process_0

        def on_process_0(what, work):
            broadcast.at_plot = what == "plot the initial predictions"
            return real_on_process_0(what, work)

        monkeypatch.setattr(multihost_utils, "broadcast_one_to_all", broadcast)
        monkeypatch.setattr(impl, "_on_process_0", on_process_0)
        monkeypatch.setattr(impl, "barrier", lambda name: None)

        with pytest.raises(dist.RankZeroFailure, match="plot the initial predictions"):
            impl.tabascal_subtraction(config, out_dir=None, log=False)

        # The worker never drew anything itself.
        assert ran == []


class TestTheLog:

    def test_only_process_0_opens_the_log(self, impl, monkeypatch, tmp_path):
        """A direct multi-process caller leaving log at its default must not have
        every rank truncate the same file."""
        log_path = tmp_path / "log.txt"
        monkeypatch.setattr(impl, "is_process_0", lambda: False)

        with impl._stdout_logger(str(log_path), True):
            print("from a worker")

        assert not log_path.exists()

    def test_process_0_tees_into_the_log(self, impl, tmp_path, capsys):
        log_path = tmp_path / "log.txt"

        with impl._stdout_logger(str(log_path), True):
            print("from process 0")

        assert "from process 0" in log_path.read_text()
        assert "from process 0" in capsys.readouterr().out

    def test_a_log_that_cannot_be_opened_is_handed_to_fail_together(
        self, impl, monkeypatch, tmp_path
    ):
        seen = _spy_fail_together(impl, monkeypatch)

        with pytest.raises(OSError):
            with impl._stdout_logger(str(tmp_path / "missing" / "log.txt"), True):
                pass

        ((what, failure),) = seen
        assert what == "open the run log"
        assert isinstance(failure, OSError)
