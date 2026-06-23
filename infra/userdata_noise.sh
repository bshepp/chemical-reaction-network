#!/bin/bash
# Experiment C — read-noise sweep (noise_read.py), run PARALLEL across all cores. The 288-cell grid
# (sigma x beta x condition x seed x {XOR, parity-3}) is embarrassingly parallel: ~hours sequential
# -> ~minutes on a 32-vCPU box. Sibling of userdata_ceiling.sh; differs in the study it runs, the
# 6 h watchdog (the parallel sweep is ~15-30 min; 6 h is generous margin), and DISTINCT S3 keys.
# Ported AWS pattern from 03-energy-based-ising/infra/userdata.sh (orig self-assembly/userdata.sh).
set -x
exec > /var/log/crn-noise.log 2>&1

# Hard watchdog: terminate within 6 h no matter what.
( sleep 21600; shutdown -h now ) &

BUCKET=3body-compute-290318
PREFIX=chemical-reaction-network

# Always upload results (if any) AND the log, then terminate, on ANY exit.
cleanup() {
  aws s3 cp /opt/crn/noise_read_results.json s3://$BUCKET/$PREFIX/out/noise_read_results.json || true
  aws s3 cp /var/log/crn-noise.log s3://$BUCKET/$PREFIX/out/noise_run.log || true
  shutdown -h now
}
trap cleanup EXIT

# Live observability: stream the log (sweep progress) to S3 every 30 s. noise_read.py writes the
# JSON only at the end (one sweep), so the log is the live signal; the result lands on completion.
( while true; do
    sleep 30
    aws s3 cp /var/log/crn-noise.log s3://$BUCKET/$PREFIX/out/noise_run.log >/dev/null 2>&1 || true
    [ -f /opt/crn/noise_read_results.json ] && \
      aws s3 cp /opt/crn/noise_read_results.json s3://$BUCKET/$PREFIX/out/noise_read_results.json >/dev/null 2>&1 || true
  done ) &

dnf install -y python3-pip
pip3 install numpy scipy

mkdir -p /opt/crn && cd /opt/crn
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

# The full read-noise sweep, parallel across all vCPUs (nproc). Writes noise_read_results.json
# (the per-(task x beta x condition) separation-vs-sigma table + the frozen classify_c verdicts).
python3 noise_read.py --nproc "$(nproc)"
aws s3 cp /opt/crn/noise_read_results.json s3://$BUCKET/$PREFIX/out/noise_read_results.json
# trap(EXIT) + the 30 s streamer upload the log/results; instance self-terminates.
