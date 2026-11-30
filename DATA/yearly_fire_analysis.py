import argparse
import re
import textwrap
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# Adjustable settings
BASELINE_SECONDS = 10
FALLBACK_BASELINE_SECONDS = 3
SIGMA = 2.5
CONSECUTIVE = 20
INTERVAL = 4
HEAT_FLUX_UNIT = 'V'  # Change to kW/m² if your data are calibrated
HEAT_OF_COMBUSTION = 17.7  # kJ/g; g/s times kJ/g gives kW (estimated HRR)
TAIL_FRACTION = 0.30  # Only examine final 30% of elapsed experiment time
TAIL_WINDOW = 12  # preceding MLR samples for local baseline
TAIL_JUMP_FACTOR = 5.0
TAIL_MIN_FRACTION_OF_PEAK = 0.10
TAIL_MIN_JUMP = 0.1  # g/s
HAS_HEADER = True
ROWS, COLS = 4, 2


def choose_folders():
    from tkinter import Tk, filedialog, messagebox
    root = Tk(); root.withdraw()
    folders = []
    try:
        while True:
            folder = filedialog.askdirectory(title='Select a folder containing CSV files')
            if not folder:
                break
            folders.append(folder)
            if not messagebox.askyesno('Add folder', 'Select another folder?'):
                break
    finally:
        root.destroy()
    return folders


def trim_tail(t, mlr):
    """Mask MLR from the first abrupt late jump following a quiet period."""
    valid = np.flatnonzero(np.isfinite(t) & np.isfinite(mlr))
    if len(valid) < 2 * TAIL_WINDOW:
        return mlr, None
    start = t[valid[0]]
    end = t[valid[-1]]
    for i in valid:
        if i < TAIL_WINDOW or t[i] < end - TAIL_FRACTION * (end - start):
            continue
        recent = mlr[i-TAIL_WINDOW:i]
        recent = recent[np.isfinite(recent)]
        history = mlr[:i]
        history = history[np.isfinite(history)]
        if len(recent) < TAIL_WINDOW // 2 or not len(history):
            continue
        center = np.median(recent)
        noise = 1.4826 * np.median(np.abs(recent - center))
        peak = np.max(np.abs(history))
        # Require prior burning and a relatively quiet tail before cutting.
        if peak <= TAIL_MIN_JUMP or np.median(np.abs(recent)) > 0.25 * peak:
            continue
        threshold = max(TAIL_MIN_JUMP, TAIL_JUMP_FACTOR * noise,
                        TAIL_JUMP_FACTOR * abs(center),
                        TAIL_MIN_FRACTION_OF_PEAK * peak)
        if abs(mlr[i] - center) > threshold:
            cleaned = mlr.copy()
            cleaned[i:] = np.nan
            return cleaned, t[i]
    return mlr, None


def read_experiment(path):
    parts = path.stem.split('_')
    if len(parts) < 3 or not re.fullmatch(r'\d{4}', parts[2]):
        raise ValueError('third filename element is not a four-digit year')
    df = pd.read_csv(path, header=0 if HAS_HEADER else None)
    if df.shape[1] < 2:
        raise ValueError('fewer than two columns')
    data = df.iloc[:, :min(3, df.shape[1])].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    t, m = data[:, 0], data[:, 1]
    valid_t = np.isfinite(t)
    if valid_t.sum() < 2 or np.any(np.diff(t[valid_t]) <= 0):
        raise ValueError('numeric time must be strictly increasing (seconds)')
    mlr = np.full(len(t), np.nan)
    if len(t) > INTERVAL:
        dt = t[INTERVAL:] - t[:-INTERVAL]
        dm = m[:-INTERVAL] - m[INTERVAL:]
        np.divide(dm, dt, out=mlr[:-INTERVAL], where=np.isfinite(dm) & np.isfinite(dt) & (dt > 0))
    mlr, cutoff = trim_tail(t, mlr)
    if cutoff is not None:
        print(f'{path.name}: MLR tail excluded from {cutoff:g} s')
    estimated = data.shape[1] < 3 or not np.any(valid_t & np.isfinite(data[:, 2]))
    q = mlr * HEAT_OF_COMBUSTION if estimated else data[:, 2]
    if not np.any(valid_t & np.isfinite(q)):
        raise ValueError('no usable measured or calculated heat values')
    return dict(path=path, year=parts[2], label=path.stem, t=t, q=q, mlr=mlr,
                estimated=estimated, cutoff=cutoff,
                heat_sync=onset_with_fallback(t, q),
                mlr_sync=onset_with_fallback(t, mlr))


def detect_onset(t, q, baseline_seconds=BASELINE_SECONDS):
    start = t[np.isfinite(t)][0]
    baseline_mask = np.isfinite(t) & np.isfinite(q) & (t >= start) & (t < start + baseline_seconds)
    baseline = q[baseline_mask]
    if len(baseline) < 3 or not np.any(t >= start + baseline_seconds):
        return None, 'insufficient baseline data'
    threshold = baseline.mean() + SIGMA * baseline.std(ddof=1)
    above = np.isfinite(t) & np.isfinite(q) & (t >= start + baseline_seconds) & (q > threshold)
    run = 0
    for i, flag in enumerate(above):
        run = run + 1 if flag else 0
        if run == CONSECUTIVE:
            return t[i - CONSECUTIVE + 1], None
    return None, 'no sustained threshold crossing'


def onset_with_fallback(t, values):
    for seconds in (BASELINE_SECONDS, FALLBACK_BASELINE_SECONDS):
        onset, reason = detect_onset(t, values, seconds)
        if onset is not None:
            return onset, seconds, None
    return None, None, reason


def threshold_note(exp):
    failed = []
    if exp['q'] is not None and exp['heat_sync'][0] is None:
        failed.append('Estimated HRR' if exp['estimated'] else 'Heat flux')
    if exp['mlr_sync'][0] is None:
        failed.append('Mass loss rate' if not failed else 'mass loss rate')
    if failed:
        return ' and '.join(failed) + ' sustained threshold was not able to be achieved'
    return None


def individual_pages(pdf, year, experiments):
    capacity = ROWS * COLS
    for offset in range(0, len(experiments), capacity):
        batch = experiments[offset:offset + capacity]
        fig, axes = plt.subplots(ROWS, COLS, figsize=(11.7, 16.5), squeeze=False)
        fig.suptitle(f'{year} | Mass loss rate and heat flux | Page {offset // capacity + 1}', fontsize=15)
        for ax, exp in zip(axes.flat, batch):
            other = ax.twinx()
            a, = ax.plot(exp['t'], exp['mlr'], color='tab:blue', lw=2.5, label='MLR')
            b, = other.plot(exp['t'], exp['q'], color='tab:red', lw=1.3, ls='--', label='Estimated HRR' if exp['estimated'] else 'Heat flux')
            ax.set(title=exp['label'], xlabel='Time (s)', ylabel='MLR (g/s)')
            ax.title.set_fontsize(9)
            other.set_ylabel('Estimated HRR (kW)' if exp['estimated'] else f'Heat flux ({HEAT_FLUX_UNIT})', color='tab:red')
            notes = []
            if exp['estimated']:
                notes.append('Heat flux is not included in the original raw data')
            if exp['cutoff'] is not None:
                notes.append(f"MLR tail excluded from {exp['cutoff']:g} s")
            warning = threshold_note(exp)
            if warning:
                notes.append(textwrap.fill(warning, width=58))
            if notes:
                ax.text(.5, -.27, '\n'.join(notes), transform=ax.transAxes, ha='center', va='top', fontsize=8)
            ax.tick_params(axis='y', labelcolor='tab:blue')
            ax.legend(handles=[a, b], fontsize=8, loc='upper left')
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(batch):]:
            ax.set_visible(False)
        fig.tight_layout(rect=(0, 0, 1, .96))
        pdf.savefig(fig); plt.close(fig)


def synced_page(pdf, year, experiments):
    kinds = [kind for kind in (False, True) if any(e['estimated'] == kind for e in experiments)]
    fig, axes = plt.subplots(len(kinds), 1, figsize=(11.7, (8.3 if len(kinds)==1 else 11.7) + .22 * sum(bool(threshold_note(e)) for e in experiments)), squeeze=False)
    fig.suptitle(f'{year} | Onset-aligned heat data')
    for ax, estimated in zip(axes.flat, kinds):
        unsynced = []
        for exp in experiments:
            if exp['estimated'] != estimated:
                continue
            onset, seconds, reason = exp['heat_sync']
            label = exp['label']
            if onset is not None and seconds != BASELINE_SECONDS:
                label += f' ({seconds:g} s baseline)'
            if onset is None:
                unsynced.append(exp['label'])
                print(f"Not synchronized: {exp['path']} ({reason}); plotting original time")
                ax.plot(exp['t'], exp['q'], lw=1.2, ls=':', label=label + ' (unsynchronized)')
            else:
                ax.plot(exp['t'] - onset, exp['q'], lw=1.2, label=label)
                print(f"{label}: onset = {onset:g} s")
        ax.axvline(0, color='gray', ls='--', lw=1)
        ax.set(title='Calculated heat release rate' if estimated else 'Measured heat flux',
               xlabel='Time relative to onset (s); original time for unsynchronized curves' if unsynced else 'Time relative to onset (s)',
               ylabel='Estimated HRR (kW)' if estimated else f'Heat flux ({HEAT_FLUX_UNIT})')
        ax.grid(alpha=.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, loc='best')
        else:
            ax.text(.5, .5, 'No valid onsets detected', transform=ax.transAxes, ha='center')
        notes = []
        if estimated:
            notes.append('Heat flux is not included in the original raw data for these curves')
        if unsynced:
            notes.append(f'{len(unsynced)} experiment(s) plotted at original times (dotted lines).')
        for exp in experiments:
            if exp['estimated'] == estimated and threshold_note(exp):
                notes.append(f"{exp['label']}: {threshold_note(exp)}")
        if notes:
            ax.text(.5, -.23, '\n'.join(notes), transform=ax.transAxes, ha='center', va='top', fontsize=9)
    fig.tight_layout(rect=(0, .02, 1, .95))
    pdf.savefig(fig); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Group fire experiment CSV files by year and create a PDF report.')
    parser.add_argument('folders', nargs='*', help='Folders to search recursively (or individual CSV paths)')
    parser.add_argument('-o', '--output', default='Yearly_Fire_Analysis.pdf')
    args = parser.parse_args()
    folders = args.folders or choose_folders()
    paths = set()
    for item in folders:
        p = Path(item).expanduser()
        if p.is_dir():
            paths.update(f.resolve() for f in p.rglob('*') if f.is_file() and f.suffix.lower() == '.csv')
        elif p.is_file() and p.suffix.lower() == '.csv':
            paths.add(p.resolve())
        else:
            print(f'Skipped invalid path: {p}')
    groups = defaultdict(list)
    for path in sorted(paths):
        try:
            exp = read_experiment(path)
            groups[exp['year']].append(exp)
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            print(f'Skipped {path}: {exc}')
    if not groups:
        print('No usable CSV files found.'); return
    output = Path(args.output)
    if output.suffix.lower() != '.pdf':
        parser.error('output must have a .pdf extension')
    with PdfPages(output) as pdf:
        for year, experiments in sorted(groups.items()):
            individual_pages(pdf, year, experiments)
        for year, experiments in sorted(groups.items()):
            synced_page(pdf, year, experiments)
    print(f'PDF saved: {output.resolve()}')


if __name__ == '__main__':
    main()
