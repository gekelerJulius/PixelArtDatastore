#!/usr/bin/env bash
# Root half of docs/redesign.md § 9. Run once, as root, with the pipeline stopped:
#
#     ! sudo bash setup-postgres.sh
#
# DESTRUCTIVE: it repartitions and formats /dev/nvme0n1 (the old Windows disk,
# 1.8 TB), confirmed free by the owner 2026-09-18. Everything else is idempotent.
set -euo pipefail

DISK=/dev/nvme0n1
MOUNT=/srv/pgdata
PGVER=17          # pgdg has 17/18; 16 is what the distro libpq is, not a constraint

# This box's LC_TIME/LC_MEASUREMENT are en_DE.UTF-8, which is not generated here,
# and initdb refuses the whole environment over it ("invalid locale settings") --
# which is where this script died the first time, after the disk and before the
# cluster. Pinning one installed locale is cheaper than generating en_DE.
export LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

[[ $EUID -eq 0 ]] || { echo "run as root"; exit 1; }
grep -q " $MOUNT " /proc/mounts && { echo "$MOUNT already mounted; skipping disk"; SKIP_DISK=1; }

# --- the PGDG apt repo: the distro has no pgvector package at all -------------
apt-get install -y curl ca-certificates gnupg
install -d /usr/share/postgresql-common/pgdg
curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc \
     -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc
echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] \
https://apt.postgresql.org/pub/repos/apt $(. /etc/os-release; echo $VERSION_CODENAME)-pgdg main" \
     > /etc/apt/sources.list.d/pgdg.list
apt-get update
apt-get install -y "postgresql-$PGVER" "postgresql-$PGVER-pgvector"

# --- the disk ----------------------------------------------------------------
if [[ -z ${SKIP_DISK:-} ]]; then
  systemctl stop "postgresql@$PGVER-main" 2>/dev/null || true
  lsblk -no MOUNTPOINT "$DISK" | grep -q . && { echo "$DISK has something mounted"; exit 1; }
  wipefs -a "$DISK"
  sgdisk -Z -n1:0:0 -t1:8300 "$DISK"
  partprobe "$DISK"; sleep 2
  # no lazy_itable_init: the one-shot ETL writes ~40 GB and should not race the
  # background inode zeroing for the same spindle
  mkfs.ext4 -L pgdata -E lazy_itable_init=0,lazy_journal_init=0 "${DISK}p1"
  mkdir -p "$MOUNT"
  UUID=$(blkid -s UUID -o value "${DISK}p1")
  grep -q "$UUID" /etc/fstab || \
    echo "UUID=$UUID $MOUNT ext4 defaults,noatime 0 2" >> /etc/fstab
  mount "$MOUNT"
fi
chown postgres:postgres "$MOUNT"; chmod 750 "$MOUNT"

# --- move the cluster onto it ------------------------------------------------
if [[ ! -d "$MOUNT/$PGVER/main" ]]; then
  systemctl stop "postgresql@$PGVER-main"
  pg_dropcluster "$PGVER" main --stop 2>/dev/null || true
  pg_createcluster --locale en_US.UTF-8 "$PGVER" main -d "$MOUNT/$PGVER/main" --start
fi

# --- tuning (§ 9: 93 GB RAM, 20 cores, NVMe) ---------------------------------
CONF="/etc/postgresql/$PGVER/main/conf.d/pad.conf"
mkdir -p "$(dirname "$CONF")"
cat > "$CONF" <<'CONFEOF'
# docs/redesign.md § 9. 93 GB RAM / 20 cores / NVMe, one application.
shared_buffers = 24GB
effective_cache_size = 64GB
maintenance_work_mem = 8GB          # HNSW and the ETL's index builds
work_mem = 64MB                     # per node, not global; the ETL raises its own
max_connections = 60                # four lanes, four scrapers, the viewer, slack
max_parallel_workers = 16
max_parallel_workers_per_gather = 4
max_parallel_maintenance_workers = 8
random_page_cost = 1.1              # NVMe
effective_io_concurrency = 200
wal_compression = zstd
max_wal_size = 16GB                 # the ETL's COPY otherwise checkpoints constantly
checkpoint_completion_target = 0.9
# 6.6M rows under constant UPDATE is the workload that bloats at the defaults
autovacuum_vacuum_scale_factor = 0.02
autovacuum_analyze_scale_factor = 0.01
autovacuum_max_workers = 6
autovacuum_vacuum_cost_limit = 2000
CONFEOF

# --- role and database -------------------------------------------------------
sudo -u postgres psql -v ON_ERROR_STOP=1 <<'SQLEOF'
DO $$ BEGIN
  IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname='juli') THEN
    CREATE ROLE juli LOGIN SUPERUSER;   -- single-user box; CREATE EXTENSION needs it
  END IF;
END $$;
SQLEOF
sudo -u postgres createdb -O juli pad 2>/dev/null || true
sudo -u juli psql -d pad -c 'CREATE EXTENSION IF NOT EXISTS vector'  # peer auth: root is not juli

systemctl restart "postgresql@$PGVER-main"
echo "ok: psql -d pad"
