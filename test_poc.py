#!/usr/bin/env python3
"""Tests for Drishti Comparison + Heatmap PoC"""
import pytest
import darshan
import pandas as pd
from poc_compare import get_metrics, compare

SAMPLE_A = "sample/jlbez_8a_benchmark_write_parallel_id1321662_8-21-5892-15802854900629188750_106.darshan"
SAMPLE_B = "sample/jlbez_8a_benchmark_write_parallel_id1322696_8-21-14519-8141979180909667175_12.darshan"

def test_get_metrics_returns_dict():
    m = get_metrics(SAMPLE_A)
    assert isinstance(m, dict)

def test_metrics_have_required_keys():
    m = get_metrics(SAMPLE_A)
    for key in ['posix_reads', 'posix_writes', 'bytes_read', 'bytes_written', 'files']:
        assert key in m, f"Missing key: {key}"

def test_metrics_are_non_negative():
    m = get_metrics(SAMPLE_A)
    for k, v in m.items():
        if k != 'file':
            assert v >= 0, f"{k} is negative: {v}"

def test_identity_invariant():
    """Comparing a file to itself must produce zero deltas."""
    ma = get_metrics(SAMPLE_A)
    mb = get_metrics(SAMPLE_A)
    for k in ma:
        if k != 'file':
            assert ma[k] == mb[k], f"Identity invariant failed for {k}"

def test_both_jobs_load():
    ma = get_metrics(SAMPLE_A)
    mb = get_metrics(SAMPLE_B)
    assert ma['posix_reads'] > 0
    assert mb['posix_reads'] > 0

def test_job_b_has_fewer_reads():
    """Sample B is a smaller job — should have fewer reads than A."""
    ma = get_metrics(SAMPLE_A)
    mb = get_metrics(SAMPLE_B)
    assert mb['posix_reads'] < ma['posix_reads']

def test_delta_sign_correctness():
    ma = get_metrics(SAMPLE_A)
    mb = get_metrics(SAMPLE_B)
    delta_reads = mb['posix_reads'] - ma['posix_reads']
    assert delta_reads < 0  # Job B has fewer reads

def test_heatmap_matrix_shape():
    """Matrix must have one row per file and one column per job."""
    import darshan, pandas as pd
    paths = [SAMPLE_A, SAMPLE_B]
    job_maps = []
    for path in paths:
        report = darshan.DarshanReport(path)
        jm = {}
        if 'POSIX' in report.records:
            df = report.records['POSIX'].to_df()
            if df:
                for fid, grp in df['counters'].groupby('id'):
                    jm[fid] = int(grp['POSIX_BYTES_READ'].sum() + grp['POSIX_BYTES_WRITTEN'].sum())
        job_maps.append(jm)
    all_fids = sorted({fid for jm in job_maps for fid in jm.keys()})
    matrix = {fid: [jm.get(fid, 0) for jm in job_maps] for fid in all_fids}
    df_heat = pd.DataFrame(matrix).T
    assert df_heat.shape[1] == len(paths), "Columns must equal number of jobs"
    assert df_heat.shape[0] == len(all_fids), "Rows must equal number of unique files"

def test_heatmap_no_negative_values():
    import darshan
    report = darshan.DarshanReport(SAMPLE_A)
    if 'POSIX' in report.records:
        df = report.records['POSIX'].to_df()
        if df:
            for fid, grp in df['counters'].groupby('id'):
                val = grp['POSIX_BYTES_READ'].sum() + grp['POSIX_BYTES_WRITTEN'].sum()
                assert val >= 0