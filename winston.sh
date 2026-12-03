#!/bin/bash
# Winston SSH helper script
# Uses the "winston" alias in ~/.ssh/config (key auth via the 1Password SSH agent).
# Usage: ./winston.sh [command]
# Examples:
#   ./winston.sh                    # Check job queue
#   ./winston.sh "tail -20 logs/soc_classify_20022.out"
#   ./winston.sh "ls -la"

WORKDIR="/data/spack/users/sturgis/winston_transfer"
CMD="${1:-squeue -u sturgis}"

ssh -o BatchMode=yes -o ConnectTimeout=10 winston "cd ${WORKDIR} && ${CMD}"
