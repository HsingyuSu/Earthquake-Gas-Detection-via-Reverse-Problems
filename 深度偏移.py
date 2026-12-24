import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False
matplotlib.use('TkAgg')
try:
    velocity_df = pd.read_csv('velocity_model.csv', header=0)
    seismic_df = pd.read_csv('seismic_traces.csv', header=0)
except Exception as e:
    raise RuntimeError(f"读取 CSV 文件失败：{e}")
seismic_data = seismic_df.values
num_time, num_traces = seismic_data.shape
num_depth, num_x = velocity_model.shape
dt = 0.001
dz = 10.0
dx = 10.0
times = np.arange(num_time) * dt
depths = np.arange(num_depth) * dz
x_coords = np.arange(num_x) * dx
plt.figure(figsize=(12, 6))
im1 = plt.imshow(velocity_model,
                 extent=[x_coords[0], x_coords[-1], depths[-1], depths[0]],
                 aspect='auto',
                 cmap='jet',
                 vmin=1500, vmax=4500)
plt.colorbar(im1, label='速度 (m/s)')
plt.title('【速度模型】地下速度分布（深度 vs. 横向位置）', fontsize=14)
plt.xlabel('横向距离 (m)')
plt.ylabel('深度 (m)')
plt.tight_layout()
plt.show(block=False)
plt.pause(0.01)
plt.figure(figsize=(12, 6))
im2 = plt.imshow(seismic_data.T,
                 extent=[times[0], times[-1], x_coords[0], x_coords[-1]],
                 aspect='auto',
                 cmap='gray',
                 vmin=-0.1, vmax=0.1)
plt.colorbar(im2, label='振幅')
plt.title('【地震记录】时间剖面 - 黑白显示正负振幅', fontsize=14)
plt.xlabel('时间 (s)')
plt.ylabel('横向距离 (m)')
plt.tight_layout()
plt.show(block=False)
plt.pause(0.01)
trace_index = 500
if trace_index >= num_traces:
    trace_index = num_traces - 1
    print(f"⚠️  指定道号 {trace_index+1} 超出范围，自动调整为第 {trace_index} 道")
single_trace = seismic_data[:, trace_index]
plt.figure(figsize=(10, 4))
plt.plot(times, single_trace, 'b-', linewidth=1.2, label='地震信号')
plt.fill_between(times, single_trace, 0, where=(single_trace > 0),
                 color='black', alpha=0.7, label='正振幅（压缩相位）')
plt.fill_between(times, single_trace, 0, where=(single_trace < 0),
                 color='red', alpha=0.5, label='负振幅（拉伸相位）')
plt.xlim(0, times[-1])
plt.ylim(-0.5, 0.5)
plt.xlabel('时间 (s)')
plt.ylabel('振幅')
plt.title(f'第 {trace_index} 道地震信号：正负振幅代表波的相位变化')
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right')
plt.tight_layout()
plt.show(block=False)
plt.pause(0.01)
total_samples = seismic_data.size
positive_count = np.sum(seismic_data > 0)
negative_count = np.sum(seismic_data < 0)
zero_count = np.sum(seismic_data == 0)
def kirchhoff_depth_migration(seismic_data, velocity_model, x_coords, depths, times, dt, aperture_width=600):
    num_depths, num_x = velocity_model.shape
    migrated_image = np.zeros((num_depths, num_x), dtype=float)
    v_eff = np.where((velocity_model > 0) & (np.isfinite(velocity_model)), velocity_model, 1500.0)
    dz = depths[1] - depths[0] if len(depths) > 1 else 10.0
    v_int_sq = v_eff ** 2
    integral = np.cumsum(v_int_sq * dz, axis=0)
    z_grid = depths.reshape(-1, 1) + 1e-6
    vrms = np.sqrt(integral / z_grid)
    for iz in range(num_depths):
        print(iz)
        z = depths[iz]
        for ix0 in range(num_x):
            x0 = x_coords[ix0]
            stack_val = 0.0
            local_vrms = vrms[iz, ix0]
            x_min = x0 - aperture_width
            x_max = x0 + aperture_width
            valid_indices = np.where((x_coords >= x_min) & (x_coords <= x_max))[0]
            for idx in valid_indices:
                offset = abs(x_coords[idx] - x0)
                t0 = 2 * z / local_vrms
                travel_time_sq = t0**2 + (offset**2) / (local_vrms**2 + 1e-6)
                if travel_time_sq <= 0:
                    continue
                travel_time = np.sqrt(travel_time_sq)
                it = int(travel_time / dt + 0.5)
                if 0 <= it < len(times):
                    stack_val += seismic_data[it, idx]

            migrated_image[iz, ix0] = stack_val
    max_abs = np.max(np.abs(migrated_image)) + 1e-8
    return migrated_image / max_abs
migrated_image = kirchhoff_depth_migration(
    seismic_data, velocity_model, x_coords, depths, times, dt, aperture_width=600
)
plt.figure(figsize=(12, 6))
vmax = np.percentile(np.abs(migrated_image), 95)  # 增强对比度
im3 = plt.imshow(migrated_image,
                 extent=[x_coords[0], x_coords[-1], depths[-1], depths[0]],
                 aspect='auto',
                 cmap='gray',
                 vmin=-vmax, vmax=vmax)
plt.colorbar(im3, label='成像强度')
plt.title('【Kirchhoff 深度偏移成像结果】地下反射界面真实结构', fontsize=14)
plt.xlabel('横向距离 (m)')
plt.ylabel('深度 (m)')
plt.tight_layout()
plt.show()
