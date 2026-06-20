#!/bin/bash
# Ported + adapted from 03-energy-based-ising/infra/userdata.sh (house AWS pattern, which itself
# ports from self-assembly/userdata.sh). Adapted for the chemical-reaction-network headline run:
# this substrate needs scipy (solve_ivp BDF + optimize), not just numpy, and runs headline_study.py.
set -x
exec > /var/log/crn-study.log 2>&1

# Hard watchdog: terminate within 2 h no matter what happens below. The bounded ceiling (capped
# evals + per-relaxation wall budget) should finish in well under an hour on 32 cores; 2 h is margin.
( sleep 7200; shutdown -h now ) &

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

# Live observability: stream the log + partial results to S3 every 30 s so progress is watchable
# (the EXIT trap is unreliable on a watchdog 'shutdown' kill, which is what left us blind before).
( while true; do
    sleep 30
    aws s3 cp /var/log/crn-study.log s3://$BUCKET/$PREFIX/out/run.log >/dev/null 2>&1 || true
    [ -f /opt/crn/headline_results.json ] && \
      aws s3 cp /opt/crn/headline_results.json s3://$BUCKET/$PREFIX/out/headline_results.json >/dev/null 2>&1 || true
  done ) &

dnf install -y python3-pip
pip3 install numpy scipy

mkdir -p /opt/crn && cd /opt/crn
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

# Headline verdict table (bounded multi-seed ceiling, all cores) + parity-3 representability gate.
python3 headline_study.py --out headline_results.json --repr-hidden 4,6,8
aws s3 cp /opt/crn/headline_results.json s3://$BUCKET/$PREFIX/out/headline_results.json
# trap(EXIT) + the 30s streamer upload the log/results; instance self-terminates.
