import datetime
import warnings
from typing import Literal, Optional

import numpy as np
import polars as pl
from scipy.interpolate import CubicSpline
from scipy.linalg import qr, solve
from scipy.sparse import csr_matrix

from pytecgg.tec_calibration.calibration_preprocessing import (
    _polynomial_expansion,
    _preprocessing,
    _mapping_function,
)
from pytecgg.context import GNSSContext
from pytecgg.tec_calibration.constants import BDS_GEO

BiasModel = Literal["arc", "satellite", "hybrid"]
# Spread [slant TECU] allowed between the arc biases of one satellite in "hybrid"
# mode. Chosen on co-located receivers over two months (May and October 2024)
# at low, mid and high latitude: it improved their agreement in every band,
# storm days included, while 0.1 helped more at low latitude but hurt at high.
_HYBRID_SIGMA = 0.5


def _batch_minutes(
    batch_duration: datetime.timedelta, batch_size_epochs: Optional[int]
) -> float:
    """Batch length in minutes, honouring the deprecated `batch_size_epochs`."""
    if batch_size_epochs is not None:
        warnings.warn(
            "`batch_size_epochs` is deprecated, use `batch_duration` "
            "(a timedelta) instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        return float(batch_size_epochs)
    if batch_duration <= datetime.timedelta(0):
        raise ValueError("`batch_duration` must be positive.")
    return batch_duration.total_seconds() / 60


def _gg_calibration(
    df_clean: pl.DataFrame,
    batch_length_mins: float = 15,
    max_degree: int = 4,
    bias_model: BiasModel = "arc",
) -> dict[str, float]:
    """
    Calibrate GNSS arcs using polynomial expansion and batch QR decomposition.

    The function processes batches of epochs, computes polynomial terms, and solves
    for arc-level biases using a QR approach.

    Parameters
    ----------
    df_clean : pl.DataFrame
        Preprocessed DataFrame containing:
        - gflc_vert: vertical TEC observations
        - mapping: mapping function values
        - modip_ipp, modip_rec: MoDip parameters
        - lat_ipp, lon_ipp, lat_rec, lon_rec: coordinates
        - id_arc_valid: validated arc identifiers
    batch_length_mins : float, optional
        Length in minutes of the calibration batch. Default is 15.
    max_degree : int, optional
        Maximum degree of the polynomial expansion. Default is 4.
    bias_model : {"arc", "satellite", "hybrid"}, optional
        "arc": one free bias per arc. "satellite": one bias per satellite,
        shared by all its arcs (needs the `sv` column). "hybrid": arc biases
        pulled towards a value shared by the satellite's arcs, by pseudo-
        observations (b_arc - c_sat) / _HYBRID_SIGMA = 0 weighted against the
        data noise estimated from the batch residuals. Default is "arc".

    Returns
    -------
    dict[str, float]
        Dictionary mapping arc identifiers to estimated biases.
    """
    if bias_model not in ("arc", "satellite", "hybrid"):
        raise ValueError(
            f"bias_model must be 'arc', 'satellite' or 'hybrid', got {bias_model!r}"
        )
    # Unknown each observation's bias belongs to: its arc, or its satellite
    key = "sv" if bias_model == "satellite" else "id_arc_valid"

    df_clean = df_clean.sort(by="epoch")
    n_coeffs = max_degree + 2

    min_time, max_time = df_clean["epoch"].min(), df_clean["epoch"].max()
    interval_td = datetime.timedelta(minutes=batch_length_mins)

    int_starts = pl.datetime_range(
        start=min_time, end=max_time, interval=interval_td, eager=True
    ).alias("epoch")
    int_number = len(int_starts)

    int_mat_list = []
    int_arcs_list = []
    known_terms_list = []
    rss, dof = 0.0, 0

    list_all_used_arcs = df_clean[key].unique(maintain_order=True).to_numpy()

    for int_idx_ in range(int_number):
        start_time = int_starts[int_idx_]
        end_time = start_time + interval_td

        int_df = df_clean.filter(
            (pl.col("epoch") >= start_time) & (pl.col("epoch") < end_time)
        )

        if int_df.height == 0:
            continue

        arc_list_interval, equation_arc_idx = np.unique(
            int_df[key], return_inverse=True
        )

        poly_coeffs_matrix = _polynomial_expansion(
            int_df["modip_ipp"].to_numpy(),
            int_df["modip_rec"].to_numpy(),
            int_df["lat_ipp"].to_numpy(),
            int_df["lon_ipp"].to_numpy(),
            int_df["lat_rec"].to_numpy(),
            int_df["lon_rec"].to_numpy(),
            max_degree,
        )

        # Mapping function matrix
        num_rows_poly = poly_coeffs_matrix.shape[0]

        row_indices = np.arange(num_rows_poly)
        col_indices = equation_arc_idx
        data_values = int_df["mapping"].to_numpy()

        mapping_f_sparse = csr_matrix(
            (data_values, (row_indices, col_indices)),
            shape=(num_rows_poly, len(arc_list_interval)),
        )
        mapping_f_matrix = mapping_f_sparse.toarray()

        gflc_vert_col = int_df["gflc_vert"].to_numpy().reshape(-1, 1)

        AA = np.hstack([poly_coeffs_matrix, mapping_f_matrix, gflc_vert_col])

        triang_mat = qr(AA, mode="r")[0]

        # Diagonal element of the known-term column = norm of the batch residual
        n_cols = triang_mat.shape[1]
        if triang_mat.shape[0] >= n_cols:
            rss += triang_mat[n_cols - 1, -1] ** 2
            dof += int_df.height - (n_cols - 1)

        # Extract sub-matrices containing arc biases and known terms
        int_mat = triang_mat[n_coeffs : triang_mat.shape[1] - 1, n_coeffs:-1]
        known_term = triang_mat[n_coeffs : triang_mat.shape[1] - 1, -1]

        int_mat_list.append(int_mat)
        int_arcs_list.append(arc_list_interval)
        known_terms_list.append(known_term.reshape(-1, 1))

    # Block lengths = number of equations per interval
    blocks_length = np.array([m.shape[0] for m in int_mat_list])
    blocks_start = np.cumsum(blocks_length) - blocks_length

    total_rows = np.sum(blocks_length)
    num_all_arcs = len(list_all_used_arcs)

    full_arcbias_mat = np.zeros((total_rows, num_all_arcs))

    arc_to_full_idx = {arc: i for i, arc in enumerate(list_all_used_arcs)}

    for int_idx in range(len(int_mat_list)):

        int_arcs = int_arcs_list[int_idx]
        int_mat = int_mat_list[int_idx]

        start_row = blocks_start[int_idx]
        block_len = blocks_length[int_idx]
        end_row = start_row + block_len

        int_arcs_idx_in_full_list = np.array(
            [arc_to_full_idx[arc_id] for arc_id in int_arcs], dtype=int
        )

        full_arcbias_mat[start_row:end_row, int_arcs_idx_in_full_list] = int_mat

    known_terms_full_vec = np.vstack(known_terms_list)

    if bias_model == "hybrid":
        # One extra unknown per satellite, and one pseudo-observation per arc
        arc_sv = dict(df_clean.select("id_arc_valid", "sv").unique().iter_rows())
        sats = sorted({arc_sv[arc] for arc in list_all_used_arcs})
        sat_idx = {sv: i for i, sv in enumerate(sats)}
        lam = np.sqrt(rss / dof) / _HYBRID_SIGMA if dof > 0 else 1.0 / _HYBRID_SIGMA
        pseudo = np.zeros((num_all_arcs, num_all_arcs + len(sats)))
        pseudo[np.arange(num_all_arcs), np.arange(num_all_arcs)] = lam
        pseudo[
            np.arange(num_all_arcs),
            [num_all_arcs + sat_idx[arc_sv[arc]] for arc in list_all_used_arcs],
        ] = -lam
        full_arcbias_mat = np.vstack(
            [np.hstack([full_arcbias_mat, np.zeros((total_rows, len(sats)))]), pseudo]
        )
        known_terms_full_vec = np.vstack(
            [known_terms_full_vec, np.zeros((num_all_arcs, 1))]
        )

    global_system_matrix = np.hstack([full_arcbias_mat, known_terms_full_vec])
    full_triang_mat = qr(global_system_matrix, mode="r")[0]

    non_zero_rows_global = np.any(np.abs(full_triang_mat) > 1e-12, axis=1)
    full_triang_mat_cleaned = full_triang_mat[non_zero_rows_global, :]

    last_row = full_triang_mat_cleaned[-1, :]

    if np.all(np.abs(last_row[:-1]) < 1e-12):
        lin_sys_mat = full_triang_mat_cleaned[:-1, :]
    else:
        lin_sys_mat = full_triang_mat_cleaned

    # Extract the coefficient matrix (unknowns) and the known terms vector
    num_independent_eq = lin_sys_mat.shape[0]
    unknowns_mat = lin_sys_mat[:, :num_independent_eq]
    known_term_vec = lin_sys_mat[:, -1]

    # Solve the linear system (upper triangular)
    arc_biases = solve(unknowns_mat, known_term_vec)

    if bias_model == "satellite":
        sat_bias = dict(zip(list_all_used_arcs, arc_biases))
        return {
            arc: sat_bias[sv]
            for arc, sv in df_clean.select("id_arc_valid", "sv").unique().iter_rows()
        }
    # In "hybrid" the satellite values come after the arcs and are not returned
    return {arc_id: bias for arc_id, bias in zip(list_all_used_arcs, arc_biases)}


def _estimate_veq_nodes(
    df_clean: pl.DataFrame,
    max_degree: int = 4,
    batch_length_mins: float = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Zenith TEC (vEq) at time nodes, as in the reference GG calibration.

    The model coefficients sit on nodes `batch_length_mins` apart and are
    interpolated linearly in time between them, so a single least-squares fit
    over the whole period gives a model that is continuous in time. Each window
    between two nodes is reduced by QR to a small triangular block, and the
    stacked blocks form the global system. vEq at a node is the node's constant
    coefficient, i.e. the model at the receiver (delta lon = delta modip = 0).

    Parameters
    ----------
    df_clean : pl.DataFrame
        Preprocessed DataFrame with finite `stec`.
    max_degree : int
        Polynomial degree.
    batch_length_mins : float
        Node spacing (in minutes).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Node times in seconds from the first epoch, and vEq at those nodes.
        Nodes that no window with enough data constrains are left out.
    """
    n_coeffs = max_degree + 2
    step = batch_length_mins * 60
    t = (df_clean["epoch"] - df_clean["epoch"].min()).dt.total_milliseconds().to_numpy() / 1e3
    window = (t // step).astype(int)
    tau = (t / step - window)[:, None]

    P = _polynomial_expansion(
        df_clean["modip_ipp"].to_numpy(),
        df_clean["modip_rec"].to_numpy(),
        df_clean["lat_ipp"].to_numpy(),
        df_clean["lon_ipp"].to_numpy(),
        df_clean["lat_rec"].to_numpy(),
        df_clean["lon_rec"].to_numpy(),
        max_degree,
    )
    target = (df_clean["stec"] * df_clean["mapping"]).to_numpy()
    rows = np.hstack([P * (1 - tau), P * tau, target[:, None]])

    n_nodes = window.max() + 2
    blocks = []
    constrained = np.zeros(n_nodes, dtype=bool)
    for k in np.unique(window):
        rows_k = rows[window == k]
        # Too few observations to constrain both nodes of the window
        if rows_k.shape[0] < 2 * n_coeffs:
            continue
        # Only the top square of R is non-zero; keeping the rest would carry
        # every observation into the global system
        R = qr(rows_k, mode="r")[0][: rows_k.shape[1]]
        block = np.zeros((R.shape[0], n_nodes * n_coeffs + 1))
        block[:, k * n_coeffs : (k + 2) * n_coeffs] = R[:, :-1]
        block[:, -1] = R[:, -1]
        blocks.append(block)
        constrained[k : k + 2] = True

    if not blocks:
        return np.array([]), np.array([])

    system = np.vstack(blocks)
    coeffs = np.linalg.lstsq(system[:, :-1], system[:, -1], rcond=None)[0]

    nodes = np.flatnonzero(constrained)
    return nodes * float(step), coeffs[nodes * n_coeffs]


def calculate_tec(
    df: pl.DataFrame,
    ctx: GNSSContext,
    max_polynomial_degree: int = 4,
    batch_duration: datetime.timedelta = datetime.timedelta(minutes=30),
    exclude_bds_geo: bool = True,
    batch_size_epochs: Optional[int] = None,
    bias_model: BiasModel = "hybrid",
) -> pl.DataFrame:
    """
    Compute slant and vertical TEC (sTEC, vTEC) after per-arc bias estimation.

    Parameters
    ----------
    df : pl.DataFrame
        Input DataFrame containing GNSS observations, including:
        - gflc_levelled: leveled sTEC measurements
        - id_arc_valid: valid arc identifiers
        - ele: satellite elevation angles
    ctx : GNSSContext
        Execution context containing receiver position and IPP height.
    max_polynomial_degree : int
        Maximum degree of polynomial expansion used in calibration.
    batch_duration : datetime.timedelta
        Length of each calibration batch. Default is 30 minutes.
    exclude_bds_geo : bool
        Leave BeiDou GEO satellites (C01-C05, C59-C62) out of the fit; their
        rows are kept with null bias, stec and vtec. Default is True.
    batch_size_epochs : int, optional
        Deprecated, use `batch_duration`. Batch length in minutes (despite
        the name); when given it is used instead of `batch_duration`.
    bias_model : {"hybrid", "arc", "satellite"}
        How the arc biases of one satellite relate (each arc's bias is the
        satellite and receiver instrumental biases plus its own levelling
        error):
        - "arc": every arc gets its own free bias.
        - "satellite": all arcs of a satellite share one bias over the input.
        - "hybrid" (default): each arc keeps its own bias, pulled towards a
          value shared by the satellite's arcs; arcs poorly constrained by the
          data (short, noisy) move most.

    Returns
    -------
    pl.DataFrame
        DataFrame with additional columns:
        - bias: estimated arc-level bias
        - stec: bias-corrected slant TEC
        - vtec: vertical TEC after mapping function correction
    """
    batch_mins = _batch_minutes(batch_duration, batch_size_epochs)
    if bias_model not in ("arc", "satellite", "hybrid"):
        raise ValueError(
            f"bias_model must be 'arc', 'satellite' or 'hybrid', got {bias_model!r}"
        )
    df_fit = df.filter(~pl.col("sv").is_in(BDS_GEO)) if exclude_bds_geo else df
    if df_fit.get_column("id_arc_valid").null_count() == df_fit.shape[0]:
        warnings.warn(
            "No valid arcs found in the DataFrame, calibration cannot be performed. "
            "Try adjusting the arcs extraction parameters or try with another constellation.",
        )
        return df.with_columns(
            [
                pl.lit(None).alias("bias"),
                pl.lit(None).alias("stec"),
                pl.lit(None).alias("vtec"),
            ]
        )

    df_clean = _preprocessing(df_fit, receiver_position=ctx.receiver_pos, h_ipp=ctx.h_ipp)
    offset_by_arc = _gg_calibration(
        df_clean,
        batch_length_mins=batch_mins,
        max_degree=max_polynomial_degree,
        bias_model=bias_model,
    )

    map_ = pl.DataFrame(
        {
            "id_arc_valid": list(offset_by_arc.keys()),
            "bias": list(offset_by_arc.values()),
        }
    )

    return (
        df.join(
            map_,
            on="id_arc_valid",
            how="left",
        )
        .with_columns((pl.col("gflc_levelled") - pl.col("bias")).alias("stec"))
        .with_columns(
            (pl.col("stec") * _mapping_function(pl.col("ele"), h_ipp=ctx.h_ipp)).alias(
                "vtec"
            )
        )
    )


def calculate_vertical_equivalent(
    df_calibrated: pl.DataFrame,
    ctx: GNSSContext,
    max_polynomial_degree: int = 4,
    batch_duration: datetime.timedelta = datetime.timedelta(minutes=30),
    batch_size_epochs: Optional[int] = None,
) -> pl.DataFrame:
    """
    Compute the Vertical Equivalent (VEq) series at the station zenith,
    broadcasting a unique station-wide vertical TEC value for each epoch.

    Follows the reference GG calibration: the calibrated vertical TEC is fitted
    with the polynomial model, whose coefficients are interpolated linearly in
    time between nodes `batch_duration` apart. VEq at each node is
    the model at the receiver, and a natural cubic spline through the node
    values gives VEq at every epoch. Epochs outside the first and last node
    constrained by data get null.

    Parameters
    ----------
    df_calibrated : pl.DataFrame
        DataFrame already processed by calculate_tec().
    ctx : GNSSContext
        Context with receiver position and IPP height.
    max_polynomial_degree : int, optional
        Same degree used for calibration. Default is 4.
    batch_duration : datetime.timedelta, optional
        Spacing of the time nodes. Default is 30 minutes (the reference GG
        calibration uses 15).
    batch_size_epochs : int, optional
        Deprecated, use `batch_duration`. Node spacing in minutes (despite
        the name); when given it is used instead of `batch_duration`.

    Returns
    -------
    pl.DataFrame
        DataFrame with an additional 'veq' column.
    """
    batch_mins = _batch_minutes(batch_duration, batch_size_epochs)
    df_prep = _preprocessing(
        df_calibrated.filter(pl.col("stec").is_finite()),
        receiver_position=ctx.receiver_pos,
        h_ipp=ctx.h_ipp,
    )
    if df_prep.height == 0:
        return df_calibrated.with_columns(pl.lit(None, dtype=pl.Float64).alias("veq"))

    node_t, node_veq = _estimate_veq_nodes(
        df_prep, max_degree=max_polynomial_degree, batch_length_mins=batch_mins
    )
    if node_t.size < 2:
        return df_calibrated.with_columns(pl.lit(None, dtype=pl.Float64).alias("veq"))

    # Natural cubic spline through the node values; no extrapolation past the
    # first and last constrained node
    spline = CubicSpline(node_t, node_veq, bc_type="natural", extrapolate=False)
    t = (
        df_calibrated["epoch"] - df_prep["epoch"].min()
    ).dt.total_milliseconds().to_numpy() / 1e3

    return df_calibrated.with_columns(
        pl.Series("veq", spline(t), dtype=pl.Float64).fill_nan(None)
    )
