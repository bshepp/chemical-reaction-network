#!/bin/bash
# TARGETED parity-3 offline-ceiling run (independent CPU upper bound beside the physics-local learner).
# Sibling of userdata.sh (the full headline run); differs in three ways: it runs ONLY the parity-3
# ceiling (headline_study.py --ceiling-only, skipping the XOR + learning cells we already have
# locally), an 8 h watchdog (the parity-3 ceiling is the expensive cell — a 2 h cap killed the earlier
# full run mid-parity-3), and DISTINCT S3 output keys so it never clobbers the prior headline data.
# Ported AWS pattern from 03-energy-based-ising/infra/userdata.sh (orig self-assembly/userdata.sh).
set -x
exec > /var/log/crn-ceiling.log 2>&1

# Hard watchdog: terminate within 8 h no matter what. The bounded multi-seed ceiling (capped evals +
# per-relaxation SIGALRM budget, 12 seeds parallel on 32 cores) should land in ~1.5-5 h; 8 h is margin.
( sleep 28800; shutdown -h now ) &

BUCKET=3body-compute-290318
PREFIX=chemical-reaction-network

# Always upload results (if any) AND the log, then terminate, on ANY exit -- a partial
# parity3_ceiling.json (each width streamed as it finishes) survives a watchdog/interruption.
cleanup() {
  aws s3 cp /opt/crn/parity3_ceiling.json s3://$BUCKET/$PREFIX/out/parity3_ceiling.json || true
  aws s3 cp /var/log/crn-ceiling.log s3://$BUCKET/$PREFIX/out/ceiling_run.log || true
  shutdown -h now
}
trap cleanup EXIT

# Live observability: stream the log + partial results to S3 every 30 s so progress is watchable
# (the EXIT trap is unreliable on a watchdog 'shutdown' kill, which is what left us blind before).
( while true; do
    sleep 30
    aws s3 cp /var/log/crn-ceiling.log s3://$BUCKET/$PREFIX/out/ceiling_run.log >/dev/null 2>&1 || true
    [ -f /opt/crn/parity3_ceiling.json ] && \
      aws s3 cp /opt/crn/parity3_ceiling.json s3://$BUCKET/$PREFIX/out/parity3_ceiling.json >/dev/null 2>&1 || true
  done ) &

dnf install -y python3-pip
pip3 install numpy scipy

mkdir -p /opt/crn && cd /opt/crn
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

# Parity-3 offline ceiling ONLY (bounded multi-seed L-BFGS-B, all cores; early-exit at first
# separating width). Grows H 4 -> 6 -> 8 only if a smaller width fails to separate, so a spurious
# single-init FORECLOSE is avoided while staying targeted (H=4 alone is the expected, cheapest case).
python3 headline_study.py --ceiling-only --repr-hidden 4,6,8 --out parity3_ceiling.json
aws s3 cp /opt/crn/parity3_ceiling.json s3://$BUCKET/$PREFIX/out/parity3_ceiling.json
# trap(EXIT) + the 30 s streamer upload the log/results; instance self-terminates.
