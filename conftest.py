"""Shared pytest setup.

Force 8 logical XLA devices so the sequence-parallel mesh is available even
when running pytest on a CPU-only laptop. This must run before JAX is imported
anywhere, so it lives in conftest.py at the package root.
"""
import os

# Setdefault, not direct assignment — respect anything the user set in the env.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
