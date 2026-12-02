# Astronomical Visibility Components

Astronomical visibility components write the model of the sky, $V^\text{AST}$, into the `vis_ast` state key, which the [gain component](gains.md) then combines with the RFI visibilities. Both components *add* into `vis_ast` rather than assign it — the model zeroes it before the forward chain runs — so they can be listed together, in either order, and the sky is then their sum.

## Gaussian-process sky - {class}`~tabascal.components.ast_vis.GPVisAst`

A flexible, per-baseline model of the sky. Each baseline's visibilities are a Gaussian process over frequency and time, carried as Fourier modes of a padded grid: the latent parameters are standard normals, scaled by the square root of a power spectrum whose knee is the correlation bandwidth `corr_freq_hz` along the delay axis and the baseline's own maximum fringe rate (set by `fov_deg`) along the time axis. The spectrum is normalised so that `std_jy` is the prior width of the complex visibility, and modes below `cutoff` times the largest are not fitted. `transform` chooses how the modes become visibilities: per-axis matrices (`dft`, the default) or a padded inverse FFT (`fft`); the two agree to round-off.

Because every baseline is free, this model can absorb anything the data offers it — including a gain, which makes a fitted per-antenna gain unidentifiable next to it. See [Astronomical Signal](../config.md#astronomical-signal) for every key, its default and how `std_jy` is measured from the data.

## Fixed discrete sky - {class}`~tabascal.components.ast_vis.DiscreteSkyVis`

The visibilities of a known catalogue of point and elliptical-Gaussian sources, by direct Fourier sum with the full `w` term. It reads `ast_radec`, `ast_I` and `ast_shape` from the state, so it runs after {class}`~tabascal.components.ast_signal.FixedDiscreteSky`, which provides them. It fits nothing: it exists to give a fitted gain a sky it cannot deform. See [A fixed sky of discrete sources](../config.md#a-fixed-sky-of-discrete-sources).
