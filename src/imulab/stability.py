"""Static gyro characterization with an independent motion test."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import fusion
from .sensors import IMUConfig, simulate_imu
from .trajectory import Trajectory, generate_brush_motion


def allan(rate, hz):
    """Overlapping Allan deviation for uniformly spaced rate samples, per axis."""
    x = np.asarray(rate, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or len(x) < 8 or not np.isfinite(x).all():
        raise ValueError("Expected at least eight finite XYZ samples")
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("Expected a positive sample rate")
    sums = np.vstack((np.zeros(3), x.cumsum(axis=0)))
    rows = []
    m = 1
    while m <= len(x)//4:
        differences = (sums[2*m:] - 2*sums[m:-m] + sums[:-2*m]) / m
        sigma = np.sqrt(np.mean(differences**2, axis=0)/2)
        rows.append([m/hz, *sigma])
        m *= 2
    return np.array(rows)


def rest_bias(gyro, block=60):
    """Median of block means for a known stationary interval, in input units."""
    x = np.asarray(gyro, dtype=float)
    if block < 1 or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3*block or not np.isfinite(x).all():
        raise ValueError("Need three complete stationary blocks")
    means = x[:len(x)//block*block].reshape(-1, block, 3).mean(axis=1)
    return np.median(means, axis=0)


def study(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(exist_ok=True, parents=True)
    hz = 120
    t = np.arange(hz*120)/hz
    static = Trajectory(t, np.zeros((len(t),3)), np.tile([1.,0,0,0], (len(t),1)))
    bias = [.4, -.25, .6]

    def sample(truth, seed):
        return simulate_imu(truth, IMUConfig(seed=seed, gyro_bias_dps=bias,
                            gyro_noise_dps=.12, gyro_bias_walk_dps=.002, accel_noise=.03))

    rest = sample(static, 901)
    estimate = rest_bias(rest.gyro[:hz*10])
    curve = allan(np.rad2deg(rest.gyro), hz)
    np.savetxt(out/"allan.csv", curve, delimiter=",", header="tau_s,x_dps,y_dps,z_dps", comments="")
    rows = []
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j, axis in enumerate("xyz"):
        a.loglog(curve[:,0], curve[:,j+1], "o-", label=axis)
    a.set(xlabel="Cluster time (s)", ylabel="Overlapping Allan deviation (deg/s)")
    a.legend()
    for seed in range(5):
        truth = generate_brush_motion(duration=20., seed=seed)
        imu = sample(truth, 100+seed)
        for label, correction in (("raw", 0.), ("calibrated", estimate)):
            gyro = imu.gyro-correction
            q = truth.quat[0]
            estimates = dict(integration=fusion.gyro_integration(q, gyro, imu.dt),
                complementary=fusion.complementary(q, gyro, imu.accel, imu.dt),
                ekf=fusion.ekf(q, gyro, imu.accel, imu.dt)[0])
            for method, orientation in estimates.items():
                err = fusion.orientation_errors(truth.quat, orientation)
                rows.append(dict(seed=seed, method=method, mode=label, **fusion.summarize_errors(err)))
                if seed == 0:
                    b.plot(imu.t, err["total_deg"], label=f"{method} {label}")
    b.set(xlabel="Time (s), motion seed 0", ylabel="Orientation error (degrees)")
    b.legend(fontsize=7)
    fig.suptitle("Synthetic IMU | independent stationary calibration and circular motion")
    fig.savefig(out/"stability.png", dpi=140)
    with (out/"motion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    result = dict(injected_dps=bias, estimate_dps=np.rad2deg(estimate).tolist(),
                  white_noise_sample_dps=curve[0,1:].tolist())
    for method in estimates:
        for mode in ("raw","calibrated"):
            group = [r for r in rows if r["mode"] == mode and r["method"] == method]
            result[method+"_"+mode] = {key:float(np.mean([r[key] for r in group]))
                for key in ("total_rmse_deg","heading_drift_deg")}
    (out/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/stability"))
    study(parser.parse_args().out)
