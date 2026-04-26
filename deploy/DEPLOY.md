# Deploying mcp-knowledge-base-template

Steps to run this server on a small VPS behind Caddy with token-in-URL
auth.

## Prerequisites

- A VPS with Ubuntu 22.04+ or Debian 12+
- A domain pointing at the VPS (A record)
- Python 3.10 or newer
- `caddy` installed (https://caddyserver.com/docs/install)
- A user `mcp` (or substitute) for the service

## 1. Set up the application

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin mcp
sudo mkdir -p /opt/mcp-kb
sudo chown mcp:mcp /opt/mcp-kb

sudo -u mcp git clone https://github.com/danielkliem/mcp-knowledge-base-template.git /opt/mcp-kb
cd /opt/mcp-kb
sudo -u mcp python3 -m venv .venv
sudo -u mcp /opt/mcp-kb/.venv/bin/pip install -r requirements.txt
```

## 2. Initialise the database

Either start with the seed data:

```bash
sudo -u mcp /opt/mcp-kb/.venv/bin/python seed.py
```

Or write your own loader against `schema.sql` and replace `seed.py`.

## 3. (Optional) Generate embeddings

Required only if you want hybrid (FTS5 + semantic) search. The first
run downloads the model (~120 MB).

```bash
sudo -u mcp /opt/mcp-kb/.venv/bin/python embed.py
```

The server falls back to FTS5-only search if no embeddings are present.

## 4. Generate an auth token

```bash
openssl rand -hex 32
```

Copy the output. You will use it twice: in the systemd unit (as
`MCP_KB_API_TOKEN`) and in the Caddyfile (in the URL path).

## 5. Install the systemd service

Copy the example service:

```bash
sudo cp /opt/mcp-kb/deploy/systemd.service.example /etc/systemd/system/mcp-kb.service
```

Edit `/etc/systemd/system/mcp-kb.service` and uncomment the
`MCP_KB_API_TOKEN` line, pasting in your token. Then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now mcp-kb.service
sudo systemctl status mcp-kb.service
```

The server should now be listening on `127.0.0.1:8000`.

## 6. Configure Caddy

Copy the example Caddyfile:

```bash
sudo cp /opt/mcp-kb/deploy/Caddyfile.example /etc/caddy/Caddyfile
```

Edit `/etc/caddy/Caddyfile`:

- Replace `your-mcp.example.com` with your domain
- Replace both occurrences of `YOUR_TOKEN_HERE` with your token

Reload Caddy:

```bash
sudo systemctl reload caddy
```

## 7. Verify

From your laptop:

```bash
# Health endpoint should return JSON
curl https://your-mcp.example.com/health

# The base path should 404 (token-gated)
curl -i https://your-mcp.example.com/

# The token path should respond (200 with MCP handshake response)
curl -i https://your-mcp.example.com/mcp/YOUR_TOKEN_HERE
```

## 8. Wire into your MCP client

Claude Desktop (`claude_desktop_config.json`) supports stdio servers
natively. For an HTTP server like this one, use the streamable-http
transport in your client of choice. The full URL is:

```
https://your-mcp.example.com/mcp/YOUR_TOKEN_HERE
```

Treat that URL like a password.

## Operational notes

- Logs: `journalctl -u mcp-kb -f`
- DB backup: `sqlite3 /opt/mcp-kb/kb.db .dump > backup.sql`
- Re-run `embed.py --only-missing` after adding new documents
- Caddy serves HTTPS automatically with Let's Encrypt; no extra config
