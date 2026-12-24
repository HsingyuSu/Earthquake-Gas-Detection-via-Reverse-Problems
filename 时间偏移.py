import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
from scipy.interpolate import interp1d
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False
matplotlib.use('TkAgg')
velocity_file = 'velocity_model.csv'
seismic_file = 'seismic_traces.csv'
def read_csv_with_index_header(filepath, name):
    try:
        df = pd.read_csv(filepath, header=0, index_col=0)
        data = df.values.astype(float)
        return data, df.index.astype(str), df.columns
    except Exception as e:
        raise RuntimeError(f" messup: {e}")
try:
    seismic_data_raw, _, _ = read_csv_with_index_header(seismic_file, "seismic_traces.csv")
    dt = 0.001
    n_time_seis, n_traces = seismic_data_raw.shape
    times_seis = np.arange(n_time_seis) * dt
except Exception as e:
    raise RuntimeError(f"messup: {e}")
try:
    vel_data_raw, time_labels, trace_names = read_csv_with_index_header(velocity_file, "velocity_model.csv")
    n_vel_time, n_vel_traces = vel_data_raw.shape
    try:
        times_vel = np.array([float(label.split('=')[1]) for label in time_labels])
    except:
        times_vel = np.array([float(label) for label in time_labels])
    if n_vel_traces != n_traces:
        raise ValueError(f"{n_vel_traces}, but {n_traces}")
    velocity_model_rms = np.zeros_like(vel_data_raw)
    for trace_idx in range(n_vel_traces):
        v_int = vel_data_raw[:, trace_idx]
        v_int_sq = v_int ** 2
        integral_v2 = np.cumsum(np.diff(times_vel, prepend=0) * v_int_sq)
        t_cum = np.cumsum(np.diff(times_vel, prepend=0))
        t_cum = np.where(t_cum == 0, 1e-6, t_cum)
        v_rms = np.sqrt(integral_v2 / t_cum)
        velocity_model_rms[:, trace_idx] = v_rms
    if len(times_vel) != len(times_seis):
        print(f"timeaxis: {len(times_vel)} → {len(times_seis)}")
        interpolator = interp1d(times_vel, velocity_model_rms, axis=0,
                                kind='linear', fill_value='extrapolate', bounds_error=False)
        velocity_model_final = interpolator(times_seis)
    else:
        velocity_model_final = velocity_model_rms.copy()
except Exception as e:
    raise RuntimeError(f"failed la {e}")
def kirchhoff_time_migration(seismic_data, v_rms, times, aperture=50, smooth=True):
    n_time, n_trace = seismic_data.shape
    dt = times[1] - times[0]
    migrated = np.zeros_like(seismic_data)
    if smooth:
        from scipy.ndimage import uniform_filter1d
        v_rms = uniform_filter1d(v_rms, size=5, axis=1)
    for ix0 in range(n_trace):
        left = max(0, ix0 - aperture)
        right = min(n_trace, ix0 + aperture + 1)
        for it0 in range(10, n_time):
            t0 = times[it0]
            v_eff = np.interp(t0, times, v_rms[:, ix0])
            if v_eff <= 0:
                continue
            intensity = 0.0
            weight_sum = 0.0
            for ixr in range(left, right):
                h = abs(ixr - ix0) * 10.0
                print(ixr)
                travel_time = np.sqrt(t0**2 + (h / v_eff)**2)
                it = int(travel_time / dt)
                if it >= n_time or it < 0:
                    continue
                sample = seismic_data[it, ixr]
                w = np.exp(-0.5 * (h / (aperture * 10))**2)
                amp_weight = 1.0 / np.sqrt(travel_time + 1e-6)
                intensity += sample * w * amp_weight
                weight_sum += w * amp_weight
            if weight_sum > 0:
                migrated[it0, ix0] = intensity / weight_sum
    return migrated
migrated_image = kirchhoff_time_migration(
    seismic_data=seismic_data_raw,
    v_rms=velocity_model_final,
    times=times_seis,
    aperture=40,
    smooth=True
)
plt.figure(figsize=(12, 6))
im3 = plt.imshow(migrated_image.T, aspect='auto', cmap='gray',
                 extent=[times_seis[0], times_seis[-1], 0, n_traces-1],
                 vmin=-0.05, vmax=0.05)
plt.title("【Kirchhoff 时间偏移结果】", fontsize=14, fontweight='bold')
plt.xlabel("时间 (s)")
plt.ylabel("道号")
plt.colorbar(im3, label='成像强度')
plt.tight_layout()
plt.show()