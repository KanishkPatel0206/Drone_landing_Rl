"""
full_rl_constants.py -- the handful of constants full_rl_env.py (training)
and full_rl_controller.py (live inference) both need to agree on. Split
into its own zero-dependency file so running a trained full-RL model
(local_arena.py --policy full_rl -> full_rl_controller.py) doesn't
transitively import gymnasium/pybullet_data just for these three numbers --
those are training-only packages and shouldn't be required to just watch a
trained model fly.
"""
OBS_DIM_FULL = 14
MAX_AXY = 4.0     # m/s^2 -- max horizontal accel the policy can command
MAX_AZ = 6.0      # m/s^2 -- max vertical accel (additive to gravity compensation)
EMERGENCY_AGE_THRESH = 2.5   # seconds unseen before "target lost" counts as genuine
