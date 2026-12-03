# Winston SSH Connection

Connect to the Winston HPC cluster and execute commands.

## Connection Details
- **SSH alias:** `winston` (defined in `~/.ssh/config`: 158.143.30.9, user sturgis)
- **Authentication:** "Winston SSH" key in the 1Password SSH agent. No password is used or stored.
- **Working Directory:** /data/spack/users/sturgis/winston_transfer

## Instructions

When this skill is invoked, run the requested command on Winston over SSH. If no specific command is provided, show the job queue status.

Use this pattern:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 winston '<COMMAND>'
```

The first connection may trigger a 1Password approval prompt on the Mac. If the command fails with "Permission denied", ask the user to unlock 1Password and approve; never fall back to password authentication.

### Default command (no arguments):
```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 winston 'cd /data/spack/users/sturgis/winston_transfer && squeue -u sturgis'
```

### Common commands:
- `squeue -u sturgis` - Check job status
- `tail -n 50 logs/soc_classify_<JOBID>.out` - Show recent job output
- `ls -la` - List files in winston_transfer
- `sbatch run_soc_classify.sh` - Submit a new job

Prefix commands that act on project files with `cd /data/spack/users/sturgis/winston_transfer && `.

### File transfer:
```bash
# upload
scp -o BatchMode=yes -o ConnectTimeout=10 <local_file> winston:/data/spack/users/sturgis/winston_transfer/
# download
scp -o BatchMode=yes -o ConnectTimeout=10 winston:/data/spack/users/sturgis/winston_transfer/<remote_file> <local_dir>/
```

## Arguments
- If the user provides arguments after `/winston`, execute those as the command
- Example: `/winston squeue -u sturgis` runs the squeue command
- Example: `/winston tail logs/soc_classify_20022.out` shows job output
