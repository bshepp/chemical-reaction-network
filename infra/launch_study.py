#!/usr/bin/env python3
"""Launch one AWS spot instance to run the chemical-reaction-network HEADLINE study
(robust offline-ceiling verdict table + parity-3 representability gate).

Ported + adapted from 03-energy-based-ising/infra/launch_study.py (house AWS pattern, which ports
from 3body-poisson-algebra/infra/launch_lane_c.py). Reuses the siblings' shared compute resources
(bucket / IAM / security group / key) by user authorization; this project only WRITES to its own
S3 prefix (chemical-reaction-network/) and launches its own tagged instance.

Usage:
    python infra/launch_study.py --upload          # sync runtime modules to S3
    python infra/launch_study.py --dry-run         # show planned launch, do nothing
    python infra/launch_study.py                   # spot launch (default)
    python infra/launch_study.py --on-demand
"""
import argparse
import base64
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEMPLATE = os.path.join(HERE, "userdata.sh")
TEMPLATE_CEILING = os.path.join(HERE, "userdata_ceiling.sh")  # targeted parity-3-ceiling-only run

# AL2023 (modern Python 3 + dnf), resolved at launch.
AMI = "resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
KEY_NAME = "3body-compute2"               # shared debug key (PEM lives in 3body infra)
SECURITY_GROUP = "sg-01db2d9932427a00a"
IAM_PROFILE = "3body-profile"
INSTANCE_TYPE = "c6i.8xlarge"             # 32 vCPU compute-optimized; CPU-bound numpy/scipy + DE
JOB_NAME = "chemical-reaction-network-headline"
BUCKET = "3body-compute-290318"
PREFIX = "chemical-reaction-network"

# Runtime modules headline_study.py transitively imports (uploaded flat to s3://BUCKET/PREFIX/code/).
MODULES = ["headline_study.py", "experiment.py", "energy.py", "tasks.py", "audit.py",
           "baselines.py", "coupled_learning.py", "autocatalysis.py", "solver.py", "crn.py"]


def upload_code():
    for m in MODULES:
        src = os.path.join(ROOT, m)
        dst = f"s3://{BUCKET}/{PREFIX}/code/{m}"
        print(f"upload {m} -> {dst}")
        subprocess.run(["aws", "s3", "cp", src, dst], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="sync runtime modules to S3, then exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--on-demand", action="store_true", help="on-demand instead of spot")
    ap.add_argument("--ceiling", action="store_true",
                    help="TARGETED run: parity-3 offline ceiling only (userdata_ceiling.sh, 8 h "
                         "watchdog, results -> out/parity3_ceiling.json). Default is the full headline.")
    args = ap.parse_args()

    if args.upload:
        upload_code()
        return

    template = TEMPLATE_CEILING if args.ceiling else TEMPLATE
    job_name = (JOB_NAME + "-parity3-ceiling") if args.ceiling else JOB_NAME
    out_key = "parity3_ceiling.json" if args.ceiling else "headline_results.json"
    with open(template, "r", encoding="utf-8") as f:
        userdata = f.read()
    ud_b64 = base64.b64encode(userdata.encode("utf-8")).decode("ascii")

    cmd = [
        "aws", "ec2", "run-instances",
        "--image-id", AMI,
        "--instance-type", INSTANCE_TYPE,
        "--key-name", KEY_NAME,
        "--security-group-ids", SECURITY_GROUP,
        "--iam-instance-profile", f"Name={IAM_PROFILE}",
        "--user-data", ud_b64,
        "--tag-specifications",
        f"ResourceType=instance,Tags=[{{Key=Name,Value={job_name}}}]",
        "--instance-initiated-shutdown-behavior", "terminate",
        "--query", "Instances[0].InstanceId",
        "--output", "text",
    ]
    if not args.on_demand:
        cmd.extend(["--instance-market-options", json.dumps({
            "MarketType": "spot",
            "SpotOptions": {"SpotInstanceType": "one-time",
                            "InstanceInterruptionBehavior": "terminate"},
        })])

    if args.dry_run:
        market = "on-demand" if args.on_demand else "SPOT"
        print(f"[DRY RUN] would launch {INSTANCE_TYPE} ({market}) for {job_name}")
        print(f"  modules synced to s3://{BUCKET}/{PREFIX}/code/ ({len(MODULES)} files)")
        print(f"  userdata = {os.path.basename(template)} ({len(userdata)} bytes); "
              f"results -> s3://{BUCKET}/{PREFIX}/out/{out_key}")
        return

    market = "on-demand" if args.on_demand else "SPOT"
    print(f"Launching {INSTANCE_TYPE} ({market}) for {job_name}...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR: {res.stderr.strip()}")
        raise SystemExit(1)
    iid = res.stdout.strip()
    print(f"Instance: {iid}")
    print(f"Watch:  aws ec2 describe-instances --instance-ids {iid} "
          f"--query 'Reservations[0].Instances[0].State.Name' --output text")
    print(f"Result: aws s3 ls s3://{BUCKET}/{PREFIX}/out/{out_key}")


if __name__ == "__main__":
    main()
