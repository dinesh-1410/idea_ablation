"""Train the recurrent SAC insulin-dosing controller.

This entry-point script will read the RL config, build the Hovorka
environment on CPU, build the recurrent SAC agent on GPU, run the
training loop (with safety shield, periodic evaluation, and
checkpointing), and save the trained policy plus learning curves
under `outputs/`.
"""
