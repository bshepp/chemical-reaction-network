"""Put the repository root on sys.path so tests in tests/ can import the flat
source modules (crn, solver, tasks, audit, baselines, coupled_learning,
autocatalysis, experiment) directly. Matches the self-assembly house pattern."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
