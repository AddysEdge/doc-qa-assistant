# Deployment

The app was deployed to AWS once, checked, and torn down after a verified database recovery.
Nothing is hosted now, so there is no live URL. [README](../README.md) · [Architecture](ARCHITECTURE.md)

## The AWS deployment

This summary comes from the maintainer's private deployment record. The record itself isn't
published: its dates, addresses, logs and account details stay private.

| Area     | What ran                                                            |
| -------- | ------------------------------------------------------------------- |
| Instance | One ARM64 EC2 `t4g.small` running Ubuntu 24.04                      |
| Stack    | Docker, with Caddy in front of the app and PostgreSQL with pgvector |
| HTTPS    | A trusted certificate, obtained by Caddy                            |
| Checks   | The live application was verified over HTTPS                        |
| Backup   | An encrypted database backup, stored off the host                   |
| Recovery | Database recovery was verified with the full 2,500-chunk corpus     |
| Teardown | The instance was terminated and its infrastructure removed          |

It was a single instance for a short time. It shows that the stack deploys and recovers, not how
it behaves under sustained traffic, and there is no continuous deployment.

## Run the stack yourself

This runs the same Compose stack on your own machine over plain HTTP. Without a corpus it makes
no provider call, so placeholder API keys are enough to see it start.

```sh
docker build --target app --build-arg BUILD_SHA="$(git rev-parse HEAD)" -t docqa-app:local .
docker build --target tools -t docqa-tools:local .
cp deploy/.env.example deploy/.env
cp deploy/app.env.example deploy/app.env
```

In `deploy/.env`, set `POSTGRES_PASSWORD`, `APP_IMAGE=docqa-app:local`,
`TOOLS_IMAGE=docqa-tools:local`, `SITE_ADDRESS=http://localhost`, `HTTP_PORT=8080` and
`HTTPS_PORT=8443`. In `deploy/app.env`, set both API keys. Then:

```sh
cd deploy
docker compose run --rm tools npm run db:migrate
docker compose run --rm tools npm run budget -- create --name demo --cap-usd 1
docker compose up -d
curl http://localhost:8080/api/health
```

Health answers 503 and says the corpus isn't ingested, and a question gets `corpus_not_ready`.
To answer questions, use real keys and load a corpus that was ingested locally (see the README).
Run these from the repository root:

```sh
deploy/export-corpus.sh                      # reads the local dev database, writes corpus.dump
deploy/restore.sh corpus.dump --data-only    # loads it into the migrated stack
```

## On a server

- [`bootstrap-instance.sh`](../deploy/bootstrap-instance.sh) installs Docker and adds swap on
  Ubuntu 24.04. The images build for ARM64 and x86.
- Set `SITE_ADDRESS` to a domain whose DNS points at the host, and Caddy obtains and renews its
  certificate. Only Caddy publishes ports; allow 80 and 443 through the firewall.
- Set `DAILY_CAP_USD` and the per-address rate limits in `app.env`. The
  [template](../deploy/app.env.example) leaves them empty.
- [`backup.sh`](../deploy/backup.sh) writes a dump on the host, and
  [`restore.sh`](../deploy/restore.sh) loads one. Neither encrypts the dump nor copies it off the
  host, so do both separately.
