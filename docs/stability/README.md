# Stationary gyro calibration

From the repository root with src on PYTHONPATH, run `python -m imulab.stability --out results/stability`. The simulator supplies attitude truth. A known stationary interval of 10 s supplies the median of block means. The independent 120 s Allan trace at 120 Hz characterizes short-term noise only.

| Mean attitude RMSE (deg), five 20 s motions | Raw | Calibrated |
|---|---:|---:|
| Gyro integration | 8.40 | 0.40 |
| Complementary | 6.81 | 1.04 |
| EKF | 7.84 | 1.25 |

Gyro heading drift fell from 11.56 to 0.18 degrees. Short trials with known initial attitude favor pure integration. Temperature effects, long-term drift and real hardware remain untested.

![Synthetic calibration results](stability.png)

[Bias and errors](summary.json) / [Motion trials](motion.csv) / [Allan deviation](allan.csv)
