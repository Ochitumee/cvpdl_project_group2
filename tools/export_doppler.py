"""Save one EchoXFlow color Doppler recording (one heartbeat, ECG phase 0-1) with its B-mode for render_flow_chamber.py.

Run with the EchoXFlow environment: python tools/export_doppler.py <recording.zarr> <out.npz> [beat index]
vel: scanner velocity, m/s, positive = toward the probe, not unwrapped. Radii in mm, angles in rad.
"""
import sys
import numpy as np
import zarr

g = zarr.open(sys.argv[1], mode="r"); b = int(sys.argv[3]) if len(sys.argv) > 3 else 1; get = lambda k: np.asarray(g[k])
sec = {s["semantic_id"]: s["geometry"] for s in dict(g.attrs)["recording_manifest"]["sectors"]}
q, tc, tb = get("timestamps/ecg_qrs_trigger_times"), get("timestamps/2d_color_doppler"), get("timestamps/2d_brightness_mode")
def polar(s, n): return (1000 * np.linspace(s["depth_start_m"], s["depth_end_m"], n[0]), s["tilt_rad"] + np.linspace(-.5, .5, n[1]) * s["width_rad"])
V, W, B = get("derived/2d_color_doppler_velocity"), get("derived/2d_color_doppler_power"), get("data/2d_brightness_mode")
k = np.flatnonzero((tc >= q[b]) & (tc < q[b + 1])); ph = lambda t: (t - q[b]) / (q[b + 1] - q[b])
near = [np.abs(tb - tc[i]).argmin() for i in k]
cr, ca = polar(sec[next(s for s in sec if "color" in s)], V.shape[1:]); br, ba = polar(sec["bmode"], B.shape[1:])
np.savez_compressed(sys.argv[2], vel=np.where(W[k] > .3, V[k], np.nan).astype(np.float32), phase=ph(tc[k]), r=cr, a=ca, bmode=B[near], br=br, ba=ba,
                    nyquist=get("derived/2d_color_doppler_raw_velocity_scale_per_frame").max(), rr=q[b + 1] - q[b])
print(len(k), "Doppler frames in the beat, RR", round(q[b + 1] - q[b], 3), "s")
