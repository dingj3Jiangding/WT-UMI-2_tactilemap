import os

# Offscreen rendering for capture tests on machines without a display (set before MuJoCo loads).
os.environ.setdefault("MUJOCO_GL", "egl")
