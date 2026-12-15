# TEC calibration ⚖️

The calibration process is a fundamental step in GNSS-based ionospheric studies. Its goal is to estimate and remove the hardware-related inter-frequency biases (often referred to as Differential Code Biases, or DCBs) from both the transmitting satellites and the receiving hardware.

`PyTECGg` implements a modern version of the calibration algorithm described by [**Ciraolo et al. (2007)**](https://link.springer.com/article/10.1007/s00190-006-0093-1). This approach addresses the systematic errors introduced during the "levelling" process (where carrier-phase observations are aligned with code-delay data) and accounts for the short-term instability of receiver biases.

## How it works 💬

The calibration computes both slant TEC (**sTEC**) and vertical TEC (**vTEC**) by modeling the ionosphere as a thin shell at a fixed altitude. The spatial variation of the ionospheric delay is represented using a polynomial expansion of the shell up to a configurable degree (`max_polynomial_degree`, default is 4).

To ensure temporal stability and account for intra-day variations of the hardware biases, the calibration is performed in time batches whose length is set by `batch_duration`. This allows the model to remain responsive to ionospheric variations while mitigating the impact of code-delay multipath.

To calibrate your TEC data, you need the prepared `DataFrame` (containing arc-levelled combinations and IPP coordinates) and the `GNSSContext`:

```python
from datetime import timedelta

from pytecgg.tec_calibration import calculate_tec

df_calibrated = calculate_tec(
    df_final, 
    ctx=ctx,
    max_polynomial_degree=4,
    batch_duration=timedelta(minutes=30),
    bias_model="hybrid",
)
```

Calibration Parameters:

- `max_polynomial_degree`: maximum degree of the polynomial expansion used to model the ionosphere; default is 4.
- `batch_duration`: length of each batch, as a `timedelta`; smaller batches track bias variations more closely, while larger ones offer more stability; default is 30 minutes. It replaces `batch_size_epochs` (minutes, despite the name), which still works but is deprecated.
- `bias_model`: how the biases of one satellite's arcs relate to each other (see below); default is `"hybrid"`.
- `exclude_bds_geo`: leave BeiDou geostationary satellites (C01–C05, C59–C62) out of the fit; default is `True`. Their pierce points barely move, so the fit cannot tell their bias apart from the TEC above them, and including them degrades the biases of every other satellite. Their rows are kept, with null `bias`, `stec` and `vtec`.

## Bias model 🧩

Each arc's bias is the sum of the satellite and receiver instrumental biases, which are the same for every arc of that satellite through the day, and of the arc's own levelling error, which is not. `bias_model` sets how much the arcs of one satellite are allowed to differ:

- `"arc"`: every arc gets its own free bias. Nothing is assumed about the arcs of a satellite; short or noisy arcs can absorb part of the ionosphere into their bias.
- `"satellite"`: all arcs of a satellite share one bias over the whole input. No levelling error is allowed for, so a single bad arc (a missed cycle slip, strong irregularities) shifts that satellite's bias for the whole period; best suited to clean data.
- `"hybrid"` (default): each arc keeps its own bias, pulled towards a value shared by the satellite's arcs. Arcs that the data constrain well (long, clean) barely move, while short or noisy ones move most. The allowed spread is fixed at 0.5 TECU (slant), weighted against the noise measured in each fit, so it needs no tuning per station.

`"arc"` is the model PyTECGg used up to 1.6.0. The observables used for a satellite never change within a run, so all its arcs share the same instrumental biases.

## Vertical Equivalent ↕️

While `vtec` provides a vertical estimation for each satellite's specific IPP, the Vertical Equivalent (**VEq**) represents the synthetic state of the ionosphere directly above the GNSS station (zenith).

`veq` is derived from the constant coefficient of the ionospheric model. Since the model is centered on the receiver's coordinates, evaluating the polynomial at the station's zenith isolates the local ionospheric contribution, effectively filtering out spatial gradients captured by different satellites and providing a unique value for the station.

As in the reference GG calibration, the model is fitted to the calibrated vertical TEC with its coefficients placed on time nodes `batch_duration` apart and interpolated linearly between them, so a single fit covers the whole period. A natural cubic spline through the node values then gives `veq` at every epoch; epochs beyond the first or last node supported by data are left null.

```python
from pytecgg.tec_calibration import calculate_vertical_equivalent

df_veq = calculate_vertical_equivalent(
    df_calibrated, 
    ctx=ctx,
    max_polynomial_degree=4,
    batch_duration=timedelta(minutes=30)
)
```

`veq` becomes valuable for station-level time-series analysis, as it mitigates individual satellite vulnerabilities.

## Wrapping up 🏁

These functions estimate instrumental offsets and append calibrated physical values to the `DataFrame`. You can verify the results by inspecting the estimated biases, absolute TEC values, and the vertical equivalent over the station.

=== "Code"
    ```python
    df_veq.filter(
        pl.col("id_arc_valid").is_not_null()
    ).select(
        [
            "epoch",
            "sv",
            "id_arc_valid",
            "gflc_levelled",
            "azi",
            "ele",
            "bias",
            "stec",
            "vtec",
            "veq",
        ]
    ).head()
    ```
=== "Example Output"

    | epoch | sv | id_arc_valid | gflc_levelled | azi | ele | bias | stec | vtec | veq |
    | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
    | 2025-04-05 00:00:00 | G05 | "grot_g05_20250405_001" | -21.81 | 313.73 | 30.60 | -34.04 | 12.23 | 7.07 | 9.77 |
    | 2025-04-05 00:00:00 | G07 | "grot_g07_20250405_001" | -29.87 | 49.06 | 61.13 | -40.82 | 10.94 | 9.73 | 9.77 |
    | 2025-04-05 00:00:00 | G14 | "grot_g14_20250405_001" | -10.65 | 165.57 | 24.03 | -32.77 | 22.12 | 11.07 | 9.77 |
    | 2025-04-05 00:00:00 | G30 | "grot_g30_20250405_001" | 0.05 | 237.84 | 79.88 | -10.34 | 10.39 | 10.24 | 9.77 |
    | 2025-04-05 00:00:30 | G05 | "grot_g05_20250405_001" | -21.84 | 13.67 | 30.80 | -34.04 | 12.20 | 7.08 | 9.77 |

The new columns represent:

- `bias`: estimated instrumental bias (in TECu) for the specific arc and batch.
- `stec`: sTEC, corrected for hardware biases.
- `vtec`: final vTEC, obtained by applying the mapping function to the sTEC.
- `veq`: time series of the "equivalent" vertical TEC above the station (zenith).

As shown below, while the scattered points represent **vTEC** at each satellite's IPP, the **VEq** solid line represents an estimation of the ionosphere directly above the station zenith. A good alignment of the different satellite tracks, which would otherwise be scattered at different vertical offsets, indicates that instrumental biases have been successfully estimated and removed.

![TEC calibration](../images/tec_calibration.png)

!!! tip "Absolute TEC"
    Unlike the relative geometry-free combination, vTEC provides the absolute electron content, making it directly comparable across different stations and satellites.

!!! tip "vTEC *vs* VEq"
    Unlike `vtec`, which shows different values for each satellite due to their different geographic IPP positions, `veq` provides a unique value per epoch, making it the ideal product for local ionospheric trend analysis.

--8<-- "includes/abbreviations.md"