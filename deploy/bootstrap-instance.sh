#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu 24.04 LTS instance (run with sudo): Docker Engine with the
# Compose plugin from Docker's apt repository, and a 2 GB swap file against memory spikes
# (SPEC §7). Not yet run on a real instance: check each step's output the first time.
set -euo pipefail

# Docker's official repository (docs.docker.com/engine/install/ubuntu).
apt-get update
apt-get install -y ca-certificates curl
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME:-$VERSION_CODENAME} stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
systemctl enable --now docker
usermod -aG docker "${SUDO_USER:-ubuntu}"

# Swap: a 2 GB instance can spike past its RAM during an image pull or a big query.
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi
docker --version
docker compose version
swapon --show
