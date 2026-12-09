#!/bin/bash
# RagMIND on EC2 (Amazon Linux 2023): Docker app behind Caddy (automatic HTTPS).
set -euxo pipefail
exec > >(tee -a /var/log/ragmind-setup.log) 2>&1

# 2 GB swap: the image build (pip install, model download, index build) needs more than 1 GB.
if [ ! -f /swapfile ]; then
  dd if=/dev/zero of=/swapfile bs=1M count=2048
  chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

dnf install -y docker git
systemctl enable --now docker

mkdir -p /opt/ragmind
cat > /opt/ragmind/Caddyfile <<'EOF'
ragmind.jamson.dev {
	reverse_proxy ragmind:10000 {
		# stream SSE tokens immediately
		flush_interval -1
	}
}
EOF

cat > /opt/ragmind/deploy.sh <<'EOF'
#!/bin/bash
# Pull main, rebuild the image, restart the app container. Safe to re-run.
set -euo pipefail
exec >> /var/log/ragmind-deploy.log 2>&1
echo "=== deploy $(date -u +%FT%TZ)"
cd /opt/ragmind
if [ -d src/.git ]; then
  git -C src fetch -q origin main && git -C src reset -q --hard origin/main
else
  git clone -q https://github.com/Bawilla/ragmind.git src
fi
echo "commit $(git -C src rev-parse --short HEAD)"
docker build -q -t ragmind:latest src
umask 077
KEY=$(aws ssm get-parameter --region eu-north-1 --name /ragmind/GROQ_API_KEY \
      --with-decryption --query Parameter.Value --output text)
printf 'GROQ_API_KEY=%s\n' "$KEY" > /opt/ragmind/.env
docker network inspect ragmind-net >/dev/null 2>&1 || docker network create ragmind-net
docker rm -f ragmind >/dev/null 2>&1 || true
# Same limits as Render's free tier for memory; CPU is the instance's own.
docker run -d --name ragmind --network ragmind-net --restart unless-stopped \
  --memory=512m --memory-swap=512m --env-file /opt/ragmind/.env ragmind:latest
if ! docker ps --format '{{.Names}}' | grep -qx caddy; then
  docker rm -f caddy >/dev/null 2>&1 || true
  docker run -d --name caddy --network ragmind-net --restart unless-stopped \
    -p 80:80 -p 443:443 -p 443:443/udp \
    -v /opt/ragmind/Caddyfile:/etc/caddy/Caddyfile:ro \
    -v caddy_data:/data -v caddy_config:/config caddy:2.8
fi
echo "deploy done"
EOF
chmod 700 /opt/ragmind/deploy.sh
/opt/ragmind/deploy.sh
echo "setup done"
