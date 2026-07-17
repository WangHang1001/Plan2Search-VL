# Request: Allow Jina Reader Through Cluster HTTP Proxy

Please allow the cluster HTTP proxy `192.168.10.22:3128` to establish
HTTPS CONNECT tunnels to Jina AI Reader endpoints required by the
OpenSearch-VL online evaluation pipeline.

## Required Destinations

- `r.jina.ai:443`
- `s.jina.ai:443`
- `jina.ai:443`
- `api.jina.ai:443`

The minimum required endpoint for the current code path is:

- `r.jina.ai:443`

## Why This Is Needed

OpenSearch-VL's `text_search` tool uses:

- Serper for search result retrieval
- Jina Reader for fetching and converting search-result webpages into
  LLM-friendly text

The code reads webpage content through `JINA_READER_URL`, which defaults to:

```bash
https://r.jina.ai/
```

Without Jina Reader access, the evaluation can still fall back to Serper
snippets, but it cannot reproduce the intended full webpage-reading behavior.

## Current Proxy Behavior

The cluster has no direct public network access, so external services must go
through:

```bash
http://192.168.10.22:3128
```

The proxy works for other evaluation services:

- `google.serper.dev:443`
- `api.brightdata.com:443`
- `multimodalsearch-1322826051.cos.ap-guangzhou.myqcloud.com:443`

However, Jina endpoints currently time out during CONNECT.

## Minimal Reproduction

Run from the management node or a compute node:

```bash
curl -v --max-time 20 \
  -x http://192.168.10.22:3128 \
  https://r.jina.ai/https://example.com
```

Observed result:

```text
* Connected to 192.168.10.22 (192.168.10.22) port 3128
* Establish HTTP proxy tunnel to r.jina.ai:443
> CONNECT r.jina.ai:443 HTTP/1.1
> Host: r.jina.ai:443
...
* Operation timed out after 20001 milliseconds with 0 out of 0 bytes received
curl: (28) Operation timed out
```

The same timeout occurs for:

```bash
curl -v --max-time 20 -x http://192.168.10.22:3128 https://jina.ai/reader/
curl -v --max-time 20 -x http://192.168.10.22:3128 https://api.jina.ai/v1/embeddings
curl -v --max-time 20 -x http://192.168.10.22:3128 https://s.jina.ai/?q=OpenAI
```

## Requested Change

Please update the proxy ACL / firewall / DNS policy so that HTTPS CONNECT to
the Jina domains above is allowed and routable from cluster nodes.

After the change, this command should return webpage text or JSON rather than
timing out:

```bash
curl -L --max-time 60 \
  -x http://192.168.10.22:3128 \
  -H 'Accept: application/json' \
  https://r.jina.ai/https://example.com
```

