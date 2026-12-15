"""Compare simulated surface temperatures with the heating branch of Herlach Fig. 1.13.

The two readouts use the same pyrometer curve. Supply the Wiley chapter PDF:
https://catalogimages.wiley.com/images/db/pdf/9783527331222.excerpt.pdf#page=20

Requires NumPy, pypdf, Pillow and Poppler's pdftoppm on PATH.
"""

import argparse
import csv
import hashlib
from io import BytesIO
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from pypdf import PdfReader

from check_observables import read_history


PDF_DIGESTS = {
    "6bb88118792e0eae4e638c29d0d745aad50198f3cf4abed0b425367e550f2761",
    "3f7f8b6491bcf190d8f06d7fb316357bf58dd0f795bc0184b5599f927c5bc301",
}


def vector_points(path):
    """Read marker centers in drawing order, including repeated time coordinates."""
    ops = PdfReader(path).pages[19].get_contents().get_data().splitlines()
    x, y = 0.0, 0.0
    stack, xticks, yticks, centers = [], [], [], []
    for i, op in enumerate(ops):
        if op == b"q":
            stack.append((x, y))
        elif op == b"Q":
            x, y = stack.pop()
        elif op.endswith(b" cm"):
            m = op.split()
            if m[:4] != [b"1", b"0", b"0", b"1"]:
                raise ValueError("Unexpected non-translation in graphic.")
            x += float(m[4])
            y += float(m[5])
        # Lower and left major ticks in the inset. The uppermost tick is
        # drawn in the path forming the left edge.
        if 37916 <= i < 38054:
            if op == b"0 1.502 l":
                xticks.append(x)
            if op == b"1.548 0 l":
                yticks.append(y)
            if op == b"1.548 83.914 l":
                yticks.append(y + 83.914)
        if i >= 38089 and op == b"0.00003 0.99399 1 0.00003 K":
            # The circle begins at its right edge. The second cubic Bezier
            # ends at its left edge. Average those two abscissae.
            end = ops[i + 6].split()
            assert ops[i + 4] == b"0 0 m" and end[-1] == b"c" and float(end[5]) == 0
            assert -2.47 < float(end[4]) < -2.45
            centers.append((x + float(end[4]) / 2, y))
    assert len(centers) == 9418 and len(xticks) == 10 and len(yticks) == 7
    x, y = np.array(centers).T
    assert np.all(np.diff(x) >= 0)
    time = np.polyval(np.polyfit(xticks[::-1], np.arange(1, 11), 1), x)
    temperature = np.polyval(np.polyfit(yticks[::-1], np.arange(1700, 2301, 100), 1), y)
    return trim(np.column_stack((time, temperature)))


def raster_points(path):
    """Use the median red pixel in each column of the inset rendered at 220 dpi."""
    png = subprocess.check_output(["pdftoppm", "-r", "220", "-f", "20", "-l", "20",
                                   "-singlefile", "-png", str(path.resolve())])
    with Image.open(BytesIO(png)) as image:
        im = np.asarray(image.convert("RGB"), dtype=np.int16)
    if im.shape[:2] != (2079, 1473):
        raise ValueError("Unexpected rendering dimensions.")
    r, g, b = im[1066:1324, 667:890].transpose(2, 0, 1)
    red = (r > 130) & (r - g > 70) & (r - b > 70)
    xy = [(667 + x, 1066 + np.median(np.flatnonzero(column)))
          for x, column in enumerate(red.T) if column.any()]
    x, y = np.array(xy).T
    time = 1 + 9 * (x - 685.5) / (1026.5 - 685.5)
    temperature = 1700 + 600 * (1323 - y) / (1323 - 1066.5)
    # Round the raster coordinates to five decimal places before interpolation.
    return trim(np.round(np.column_stack((time, temperature)), 5))


def trim(a):
    return a[:np.flatnonzero(a[:, 1] >= 2150)[0] + 1]


def upper_crossings(t, y, target):
    """Return interpolated upward crossings and their left indices and weights."""
    idx = np.flatnonzero((y[:-1] < target) & (target <= y[1:]))
    if not idx.size:
        raise ValueError(f"No upward crossing at {target}.")
    f = (target - y[idx]) / (y[idx + 1] - y[idx])
    return t[idx] + f * (t[idx + 1] - t[idx]), idx, f


def sensible_primitive(T):
    """Beta-Zr Shomate sensible enthalpy in J/kg, as in code/esl/materials.py."""
    u = T / 1000
    return 1000 * (22.00069 * u + 2.211893 * u**2 / 2 + 0.410633 * u**3 / 3
                   + 0.705368 * u**4 / 4 - 2.927135 / u) / 0.091224


def equivalent_W(t, temp, start, end, threshold_shift):
    """Treat T_pyro - threshold_shift as uniform to estimate 1900-2050 K input."""
    inside = (start < t) & (t < end)
    times = np.r_[start, t[inside], end]
    T = np.r_[1900., temp[inside] - threshold_shift, 2050.]
    mass = 6100 * 4 * math.pi * 1e-9 / 3
    dh = sensible_primitive(2050) - sensible_primitive(1900)
    emitted = 4 * math.pi * 1e-6 * 0.30 * 5.670374419e-8 * (T**4 - 300.**4)
    loss = np.sum(np.diff(times) * (emitted[1:] + emitted[:-1]) / 2)
    return (mass * dh + loss) / (end - start)


def extract_summary(label, points, threshold_shift=0, phase=None):
    t, y = points.T
    assert np.isfinite(points).all() and np.all(np.diff(t) >= 0)
    row = {"trace": label, "threshold_shift_K": threshold_shift}
    first = []
    for level in (1900, 2050, 2140):
        hits, idx, weights = upper_crossings(t, y, level + threshold_shift)
        first.append(hits[0])
        row[f"first_{level}_s"] = hits[0]
        row[f"last_{level}_s"] = hits[-1]
        row[f"count_{level}"] = len(hits)
    row["1900_to_2050_s"] = first[1] - first[0]
    row["2050_to_2140_s"] = first[2] - first[1]
    row["equivalent_input_W"] = row["volume_fraction_at_2140"] = ""
    if phase is None:
        row["equivalent_input_W"] = equivalent_W(t, y, first[0], first[1], threshold_shift)
    else:
        i = idx[0]
        row["volume_fraction_at_2140"] = phase[i] + weights[0] * (phase[i + 1] - phase[i])
    return row


def first(t, v, u):
    """Linear interpolation at first upward crossing, in the original plotting order."""
    i = np.flatnonzero((v[:-1] < u) & (v[1:] >= u))[0]
    return t[i] + (t[i + 1] - t[i]) * ((u - v[i]) / (v[i + 1] - v[i]))


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def solver(folder):
    cfg, rows, meta = read_history(folder)
    columns = ("time", "dt", "mean_surface_temperature", "liquid_fraction", "absorbed_power")
    history = {k: np.array([row[k] for row in rows]) for k in columns}
    assert cfg["radius"] == .001 and cfg["power"] == 6
    assert cfg["p"] == 2 and cfg["initial_temperature"] == 1800
    assert cfg["waist_ratio"] == .8 and cfg["delta_T"] == 10
    assert meta["status"] in ("END_TIME_REACHED", "COMPLETED_MELTING")
    assert np.all(np.diff(history["time"]) > 0)
    np.testing.assert_allclose(history["absorbed_power"], 6, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(history["dt"], cfg["dt"], atol=1e-12, rtol=1e-12)
    return cfg, history


def heating_windows(results, traces):
    """Check the effect of split and fusion enthalpy on the two heating intervals."""
    rows = [extract_summary(label, points, shift)
            for label, points in traces.items() for shift in (-5, 0, 5)]
    main = results / "cmwa_v2"
    variants = results / "revision_20261208/irradiation_material_flow"
    inputs = [
        ("a50_fine", main / "s4_Q2_32x48_a50_M0"),
        ("a65_fine", variants / "a65_fine"),
        ("a80_fine", main / "s4_Q2_32x48_a80_M0"),
    ]
    for split in (50, 80):
        inputs.extend([
            (f"a{split}_Llow", variants / f"a{split}_Llow"),
            (f"a{split}", main / f"s3_Q2_16x24_a{split}_M0_r1"),
            (f"a{split}_Lhigh", variants / f"a{split}_Lhigh"),
        ])
    for label, folder in inputs:
        cfg, h = solver(folder)
        assert cfg["split"] == int(label[1:3]) / 100
        assert cfg["emissivity"] == .30 and cfg["dt"] == .002
        points = np.column_stack((h["time"], h["mean_surface_temperature"]))
        rows.append(extract_summary(label, points, phase=h["liquid_fraction"]))
    return rows


def models(root):
    for split in (50, 80):
        for nr in (16, 32):
            nominal = (root / "results/revision_20261212" / ("base%d" % split) if nr == 16
                       else root / "results/cmwa_v2" / ("s4_Q2_32x48_a%d_M0" % split))
            pulse = root / "results/review_observables" / ("solid_a%d_Q2_%d" % (split, nr))
            for law, folder in [("nominal", nominal), ("pulse", pulse)]:
                cfg, h = solver(folder)
                assert cfg["split"] == split / 100
                assert cfg["nr_elements"] == nr and cfg["nmu_elements"] == nr * 3 // 2
                assert cfg["dt"] == (.001 if nr == 32 and law == "pulse" else .002)
                eps = .30 if law == "nominal" else .2031 + 6.362e-5 * 1975
                assert abs(cfg["emissivity"] - eps) < 1e-12
                if law == "pulse":
                    assert h["liquid_fraction"].max() < 1e-12
                yield dict(case=folder.name, branch=law, split=split, nr=nr,
                           dt_s=cfg["dt"], emittance=cfg["emissivity"]), h


def extract(points, shift, lower, upper):
    # Shift is the adjustment to the crossing thresholds on the plotted trace.
    # Equivalently subtract it from the plotted temperatures before comparison.
    t, v = points.T
    assert np.all(np.diff(t) >= 0)
    v = v - shift
    start, stop = first(t, v, lower), first(t, v, upper)
    x, i, counts = np.unique(t, return_index=True, return_counts=True)
    med = np.array([np.median(v[pos:pos + n]) for pos, n in zip(i, counts)])
    keep = (x > start) & (x < stop)
    return x[keep] - start, med[keep], stop - start


def compare(metadata, h, trace, x, y, interval, shift, lower, upper):
    t, a = h["time"], h["mean_surface_temperature"]
    start = first(t, a, lower)
    end = start + interval
    assert t[0] <= start < start+x[0] <= start+x[-1] < end <= t[-1]
    m = np.interp(start+x, t, a)
    e = m-y
    return dict(**metadata, readout=trace, shift_K=shift, lower_K=lower, upper_K=upper,
                n_distinct_times=len(e), readout_duration_s=interval,
                FE_duration_s=first(t, a, upper)-start,
                mean_difference_K=np.mean(e), mean_abs_difference_K=np.mean(abs(e)),
                rms_difference_K=np.sqrt(np.mean(e**2)), max_abs_difference_K=max(abs(e)),
                FE_mean_at_observed_end_K=np.interp(end, t, a),
                FE_fraction_at_observed_end=np.interp(end, t, h["liquid_fraction"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path, help="Wiley sample chapter containing Fig. 1.13 on page 20")
    parser.add_argument("output", type=Path, help="Directory for temperature comparisons")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory containing the computed results")
    parser.add_argument("--optical", action="store_true",
                        help="Also report heating intervals for the separate Wang optical scenarios")
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() not in PDF_DIGESTS:
        parser.error("The figure coordinates require the original Wiley chapter PDF. See --help.")
    traces = {"vector": vector_points(args.pdf), "raster": raster_points(args.pdf)}
    results = args.root / "results"
    runs = list(models(args.root))
    rows = []
    for lower, upper in [(1900, 2050), (2050, 2140), (1900, 2140)]:
        for trace, points in traces.items():
            for shift in (0, -5, 5):
                x, y, duration = extract(points, shift, lower, upper)
                for meta, h in runs:
                    if meta["branch"] == "pulse" and upper > 2050:
                        continue
                    rows.append(compare(meta, h, trace, x, y, duration, shift, lower, upper))
    windows = heating_windows(results, traces)
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output / "heating_windows.csv", windows)
    save(args.output / "heating_trace_differences.csv", rows)
    if args.optical:
        from check_matched import optics
        save(args.output / "optical_inputs.csv", optics(results))


if __name__ == "__main__":
    main()
