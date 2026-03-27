#!/usr/bin/env python3
"""
PoC: Drishti Comparison + Heatmap
Usage:
  python poc_compare.py --compare sample/fileA.darshan sample/fileB.darshan
  python poc_compare.py --heatmap sample/fileA.darshan sample/fileB.darshan
"""
import sys
import argparse
import darshan
import pandas as pd
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console(record=True)

def get_metrics(path):
    report = darshan.DarshanReport(path)
    metrics = {"file": path}
    if 'POSIX' in report.records:
        df = report.records['POSIX'].to_df()
        if df:
            c = df['counters']
            metrics['posix_reads']   = int(c['POSIX_READS'].sum())
            metrics['posix_writes']  = int(c['POSIX_WRITES'].sum())
            metrics['bytes_read']    = int(c['POSIX_BYTES_READ'].sum())
            metrics['bytes_written'] = int(c['POSIX_BYTES_WRITTEN'].sum())
            metrics['small_reads']   = int(c['POSIX_SIZE_READ_0_100'].sum() + c['POSIX_SIZE_READ_100_1K'].sum())
            metrics['files']         = len(c['id'].unique())
    if 'MPI-IO' in report.records:
        df = report.records['MPI-IO'].to_df()
        if df:
            c = df['counters']
            metrics['mpiio_coll_reads']  = int(c['MPIIO_COLL_READS'].sum())
            metrics['mpiio_coll_writes'] = int(c['MPIIO_COLL_WRITES'].sum())
    return metrics

def compare(a, b):
    ma, mb = get_metrics(a), get_metrics(b)
    keys = [k for k in ma if k != 'file']
    t = Table(title="Drishti — Job Comparison", show_header=True, header_style="bold blue")
    t.add_column("Metric", style="bold")
    t.add_column("Job A")
    t.add_column("Job B")
    t.add_column("Delta")
    for k in keys:
        va = ma.get(k, 0)
        vb = mb.get(k, 0)
        delta = vb - va
        color = "green" if delta < 0 else "red" if delta > 0 else "white"
        t.add_row(k, f"{va:,}", f"{vb:,}", f"[{color}]{delta:+,}[/{color}]")
    console.print(Panel(f"Job A: {a}\nJob B: {b}", title="Files"))
    console.print(t)

def heatmap(paths):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.colors
        import seaborn as sns
    except ImportError:
        print("Run: pip install matplotlib seaborn")
        sys.exit(1)

    # Build a per-job mapping of file id -> bytes so we can create a complete
    # matrix across all jobs (fills missing entries with 0).
    job_maps = []
    job_labels = []
    for path in paths:
        report = darshan.DarshanReport(path)
        label = path.split('/')[-1][:25]
        job_labels.append(label)
        jm = {}
        if 'POSIX' in report.records:
            df = report.records['POSIX'].to_df()
            if df:
                for fid, grp in df['counters'].groupby('id'):
                    val = int(grp['POSIX_BYTES_READ'].sum() + grp['POSIX_BYTES_WRITTEN'].sum())
                    jm[fid] = val
        job_maps.append(jm)

    # union of all file ids
    all_fids = sorted({fid for jm in job_maps for fid in jm.keys()})
    if not all_fids:
        print("No POSIX data found")
        return

    matrix = {fid: [jm.get(fid, 0) for jm in job_maps] for fid in all_fids}
    df_heat = pd.DataFrame(matrix).T
    df_heat.columns = job_labels
    df_heat = df_heat.fillna(0)
    df_heat = df_heat[df_heat.sum(axis=1) > 0]

    plt.figure(figsize=(max(6, len(paths) * 2), max(4, len(df_heat) * 0.5 + 2)))
    sns.heatmap(df_heat, cmap='YlOrRd', linewidths=0.5,
                norm=matplotlib.colors.LogNorm(
                    vmin=max(1, df_heat.values.min()),
                    vmax=df_heat.values.max()),
                yticklabels=[str(i) for i in df_heat.index])
    plt.title('Drishti I/O Heatmap — Bytes per File per Job', pad=12)
    plt.xlabel('Job')
    plt.ylabel('File ID')
    plt.tight_layout()
    out = 'drishti_heatmap.svg'
    plt.savefig(out)
    print(f"Heatmap saved: {out}")

def main():
    parser = argparse.ArgumentParser(description='Drishti PoC')
    parser.add_argument('--compare', nargs=2, metavar=('A', 'B'))
    parser.add_argument('--heatmap', nargs='+', metavar='FILES')
    args = parser.parse_args()

    if args.compare:
        compare(*args.compare)
    elif args.heatmap:
        heatmap(args.heatmap)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()