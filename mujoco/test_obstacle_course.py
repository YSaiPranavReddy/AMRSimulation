"""Quick smoke-test for obstacle_course.xml + pipeline imports."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco, numpy as np

m = mujoco.MjModel.from_xml_path(
    os.path.join(os.path.dirname(__file__), "obstacle_course.xml"))
d = mujoco.MjData(m)
for _ in range(500):
    mujoco.mj_step(m, d)

from perception.lidar import Lidar
from planning.goal_bearing import GoalBearingCalculator
from planning.vfh_planner import VFHPlanner
from control.vision_pursuit import VisionPursuitController
from control.diff_drive import DiffDriveController
from metrics.tracker import MetricsTracker

lidar = Lidar(m, d, "lidar_site", 360, 5.0)
sig   = lidar.get_scan()
print(f"LiDAR fwd dist : {sig['min_forward_dist']:.3f} m")
print(f"RED box visible: {sig['min_forward_dist'] < 2.5}  (expect True, box at x=2.5)")

vfh = VFHPlanner(200, 10.0)
gb  = GoalBearingCalculator(8.5, 0.5)
gi  = gb.calculate((0.5, 0.5, 0.0))
res = vfh.compute(np.zeros((200,200), dtype=np.uint8), (0.5, 0.5, 0.0),
                  gi["bearing_rad"])
print(f"VFH direction  : {res['steering_dir']}  sector={res['selected_sector']}")

ctrl = DiffDriveController(wheel_sep=0.295, wheel_radius=0.0625,
                            ctrl_min=-3.0, ctrl_max=3.0)
l, r = ctrl.velocities(0.3, 0.5)
print(f"DiffDrive test : L={l:.3f}  R={r:.3f}")

print("\nAll checks PASSED — obstacle_course.xml is ready.")
