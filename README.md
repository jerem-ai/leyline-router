# Leyline Router

Point an OpenAI-compatible chat client at one local endpoint. Choose a public
model ID such as `leyline/local` or `leyline/auto` and let Leyline try the
providers in your policy. You can change the underlying model, add a fallback,
or disable a provider without editing each client.

The example sends requests only to Ollama on loopback. The hosted route starts
disabled and the paid budget starts at zero.

## Quickstart

Use Python 3.11 or newer. From the repository root, install the gateway and
validate its configuration. Validation reads local files and makes no API calls.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
leyline-router --config config.example.yaml --check
```

Start Ollama on port 11434 and run `ollama pull llama3.2` once, or set
`upstream_model` in [the registry](registry/models.yaml) to a model you already
have. Start Leyline in the same shell as the activated environment.

```sh
leyline-router --config config.example.yaml
```

From another terminal, send a request and inspect the response headers.

```sh
curl -i http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "leyline/auto",
    "messages": [{"role": "user", "content": "What is 17 times 9?"}],
    "metadata": {"leyline": {"constraints": {"local_only": true}}}
  }'
```

Expect HTTP 200 and `X-Leyline-Route: laptop`. The response includes the
provider, upstream model and cost class in separate `X-Leyline-*` headers.
Set a client's base URL to `http://127.0.0.1:8790/v1`. If its SDK requires
an API key, use a dummy value. Leyline ignores the client's authorization
header and loads provider credentials separately.

## Routing rules

[config.example.yaml](config.example.yaml) points to two files. Paths resolve
relative to the config file. Restart after edits.

* The [registry](registry/models.yaml) gives each route an API base URL,
  upstream model, timeout, cooldown, capabilities and cost class. The base URL
  includes the API prefix, usually `/v1`. Leyline appends `/chat/completions`.
* The [policy](policy/leyline.policy.yaml) maps public IDs to lanes. Each lane
  lists candidates in attempt order. The compiler rejects missing routes,
  duplicate candidates and unknown fields. See the [registry schema](registry/registry.schema.json)
  and [policy schema](policy/policy.schema.json) for field types and bounds.

| Public ID | Example behavior |
| --- | --- |
| `leyline/local` | Try only the local model. |
| `leyline/auto` | Try local first. Allow the hosted fallback only when the frontier gate opens. |
| `leyline/deep` | Request the hosted route directly. This fails until you enable it. |

The short names `local`, `auto` and `deep` also work. Capability tiers are
`workhorse`, `strong` and `frontier`. Cost classes are `local`, `subscription`
and `paid`. Set them independently. Leyline trusts the registry's labels.
Check the endpoint before marking a route local.

For `auto`, the default gate admits frontier candidates for high effort,
a rescue request, or a reasoning score of at least 0.78. The score comes
from explicit hints or a keyword heuristic. Opening the gate preserves
candidate order. For example, this hint allows a frontier fallback.

```json
{"metadata": {"leyline": {"routing": {"effort": "high"}}}}
```

The optional `routing.task_flags` table can replace the gate for automatic
routing. Use `"off"` to ignore the table, `shadow` to preview the winning
row in `/admin/routing`, or `enforce` to use its candidates. The first
matching row wins. The compiler checks all 256 flag combinations for gaps
and unreachable rows. If you send `metadata.leyline.task_flags`, supply
all three booleans, `coding`, `reasoning` and `difficult`. Leyline derives
the remaining flags from the request, including tool history and input size.

Use `metadata.leyline.constraints` to narrow any chain. These checks apply
to fallback and cooldown recovery too. Leyline removes routing hints before
sending the request upstream.

```json
{
  "local_only": true,
  "allow_paid": false,
  "allow_subscription": false,
  "allowed_providers": ["ollama"],
  "upstream_model": "llama3.2"
}
```

Every field is optional. An empty provider list denies every route. Tool
history and image parts require the matching capability on the selected
route. Malformed or conflicting constraints return HTTP 400.

## Paid routes and spend caps

To opt in, provide `PROVIDER_API_KEY` in the server environment. The
registry's `${PROVIDER_API_KEY}` references that variable by name. Set
`hosted.disabled` to `false` under `routes` and choose a positive
`max_spend_cents` in the policy. Check your model ID and prices first.

Each paid attempt reserves a fixed `reserve_cents` before dispatch. For
example, a cap of 50 and a reservation of 10 allow five paid attempts.
Failures and cancellations consume their reservation because a provider
may have started processing. An attempt that would exceed the balance
is refused. Local and subscription routes remain eligible.

This caps estimated spend in one running gateway. The balance resets on
restart. Separate processes have separate budgets. Actual provider charges
depend on usage and can exceed the estimate. Set a billing limit with the
provider if you need a hard monetary ceiling.

## HTTP behavior

The FastAPI app validates the request, the router filters the chain, and
the HTTP client calls each eligible provider at most once. Timeouts,
transport failures, rate limits and server errors put a route on cooldown.
Ordinary request errors allow fallback without a cooldown. If every
eligible route is cooling down, Leyline can retry a cooled route, except
after authentication or missing credential failures. Exhaustion returns
HTTP 502 with the code `all_routes_failed`.

With `"stream": true`, Leyline forwards upstream server-sent events. A route
with `supports_streaming: false` returns a complete response that Leyline
converts into events. Once streaming begins, a disconnect ends the stream.
Leyline never splices a second provider into a partial response.

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check the gateway process. |
| `GET /v1/models` | List configured public IDs, including aliases. |
| `POST /v1/chat/completions` | Send chat messages. |
| `GET /admin/routing` | Inspect remaining cents, counters and the last 200 routing decisions in memory. |

The gateway has no inbound authentication. Keep it on loopback. Any local
client that can reach it can use enabled providers and read routing
summaries. Leyline keeps message content out of those summaries.

## Tests

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

The tests use synthetic requests, in-process providers and temporary
loopback servers. No model download, provider account or API key is needed.

[MIT license](LICENSE)
