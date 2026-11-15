print("""
pluribusGPT — Volunteer Distributed nanoGPT Training
=====================================================

Usage:
  python -m nanogpt_volunteer coordinator [options]   Start a training coordinator
  python -m nanogpt_volunteer volunteer   [options]   Connect as a compute volunteer
  python -m nanogpt_volunteer prepare     [options]   Prepare training data
  python -m nanogpt_volunteer sample      [options]   Sample from a trained checkpoint

Run each command with --help for full options.

Examples:
  # Prepare tiny shakespeare data
  python -m nanogpt_volunteer prepare

  # Start coordinator (waits for volunteers)
  python -m nanogpt_volunteer coordinator --host 0.0.0.0 --port 9876

  # Connect a volunteer
  python -m nanogpt_volunteer volunteer --host <coordinator-ip> --port 9876

  # Sample from checkpoint
  python -m nanogpt_volunteer sample --checkpoint out-volunteer/ckpt.pt
""")
