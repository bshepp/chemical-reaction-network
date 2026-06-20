#!/bin/bash
# Ported + adapted from 03-energy-based-ising/infra/userdata.sh (house AWS pattern, which itself
# ports from self-assembly/userdata.sh). Adapted for the chemical-reaction-network headline run:
# this substrate needs scipy (solve_ivp BDF + optimize), not just numpy, and runs headline_study.py.
set -x
exec > /var/log/crn-study.log 2>&1

# Hard watchdog: terminate within 4 h no matter what happens below (the offline ceiling is
# FD-through-stiff-BDF; the multi-seed fits parallelize across all cores but are still the cost).
( sleep 14400; shutdown -h now ) &

BUCKET=3body-compute-290318
PREFIX=chemical-reaction-network

# Always upload the results (if any) AND the log, then terminate, on ANY exit -- so a partial
# headline_results.json (verdict table written before the gate) survives a watchdog/interruption.
cleanup() {
  aws s3 cp /opt/crn/headline_results.json s3://$BUCKET/$PREFIX/out/headline_results.json || true
  aws s3 cp /var/log/crn-study.log s3://$BUCKET/$PREFIX/out/run.log || true
  shutdown -h now
}
trap cleanup EXIT

dnf install -y python3-pip
pip3 install numpy scipy

mkdir -p /opt/crn && cd /opt/crn
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

# Headline verdict table (robust DE ceiling, workers=-1 = all cores) + parity-3 representability gate.
python3 headline_study.py --out headline_results.json --repr-hidden 4,6,8
aws s3 cp /opt/crn/headline_results.json s3://$BUCKET/$PREFIX/out/headline_results.json
# trap(EXIT) uploads the log and terminates the instance.
