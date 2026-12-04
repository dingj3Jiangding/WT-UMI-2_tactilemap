#!/usr/bin/env bash
# On the local machine: show PACE's runs/ directory as a local folder without copying it (sshfs).
# Files are read over the network only when opened; nothing is stored locally.
#
# Usage: bash scripts/pace/mount_runs.sh [mount|unmount|status] [--rw]
#   mount (default)  read-only by default, so nothing on PACE can be changed or deleted through it
#   --rw             allow writes through the mount (use with care)
# Mount point: runs/pace_mount (override with TACTILE_MOUNT_POINT). Needs `sudo apt install sshfs`
# and a live connection to the `pace` host (`ssh -O check pace`; log in with `ssh pace` if needed).
set -euo pipefail
cd "$(dirname "$0")/../.."
host="${TACTILE_PACE_HOST:-pace}"
mount_point="${TACTILE_MOUNT_POINT:-runs/pace_mount}"
action="mount"
mode="ro"
for arg in "$@"; do
  case "$arg" in
    mount|unmount|umount|status) action="$arg" ;;
    --rw) mode="rw" ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 1 ;;
  esac
done
is_mounted() { mountpoint -q "$mount_point" 2>/dev/null; }

case "$action" in
  status)
    if is_mounted; then echo "mounted: $mount_point"; else echo "not mounted: $mount_point"; fi ;;
  unmount|umount)
    if is_mounted; then
      fusermount3 -u "$mount_point" 2>/dev/null || fusermount -u "$mount_point"
      echo "unmounted $mount_point"
    else
      echo "not mounted: $mount_point"
    fi ;;
  mount)
    command -v sshfs >/dev/null || { echo "sshfs is not installed: sudo apt install sshfs" >&2; exit 1; }
    if is_mounted; then echo "already mounted: $mount_point"; exit 0; fi
    remote_runs="${TACTILE_PACE_RUNS:-$(ssh "$host" 'echo /storage/ice1/5/0/$USER/tactile-map/runs')}"
    mkdir -p "$mount_point"
    sshfs "$host:$remote_runs" "$mount_point" \
      -o "$mode",reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,kernel_cache,auto_cache
    echo "mounted $host:$remote_runs at $mount_point ($mode)"
    echo "e.g. .venv/bin/python scripts/view_probe.py $mount_point/<run>   |   unmount: bash $0 unmount" ;;
esac
