# Threat Model

## What data this tool touches

Resume text, names, emails, phone numbers, and employment history for every
document in the corpus folder you point it at. This data is parsed, chunked,
embedded, and indexed entirely on the machine running the tool.

## What leaves the machine, and when

- **Embeddings and search**: never leave the machine. The embedding model
  and the vector/BM25 index both run locally.
- **Chat completions**: the only network calls that carry resume content.
  Each chat turn sends the retrieved evidence chunks (not the whole corpus)
  plus the user's question to whichever LLM provider is configured. This is
  explicit and provider-driven — no chat calls happen with no provider set.
- **Fully local option**: if the configured provider is a local Ollama
  server, no resume content leaves the machine at all, at any stage.

## Trust boundaries

- **The LLM provider**: sees prompt content, which includes resume excerpts
  relevant to whatever question was asked, and the provider's own retention/
  training policy applies to that data once sent. Users choosing a provider
  are making that trust decision; this tool does not vet providers' policies
  for them.
- **The API key**: stored in `~/.modern-recruiter/config.json` with
  best-effort restrictive permissions (`0600` on POSIX; Windows ACLs differ
  and are not hardened by this tool). A compromised local account can read
  it. A compromised key lets an attacker make chat calls under the user's
  provider account/billing, but does not by itself expose the local corpus
  or index — those never touch the provider.
- **The local index**: plaintext-adjacent (Chroma + JSON/SQLite), unencrypted
  at rest, inside `<corpus>/.modern-recruiter/`. Anyone with filesystem
  access to that folder has the same access as to the source resumes
  themselves — the index is not a stronger secret than the corpus it's built
  from.
- **The MCP/HTTP server surfaces**: `mcp` runs over stdio (parent-process
  trust only). `serve` binds to loopback (`127.0.0.1`) by default and has no
  built-in authentication — do not expose it on a network interface without
  putting authentication in front of it yourself.

## Explicitly out of scope

- A compromised local machine. If the OS or user account running this tool
  is compromised, the attacker has the same access to resumes and the index
  that the tool itself has. This tool does not defend against that.
- Multi-tenant / multi-user deployments. This is a single-operator local
  tool; it has no user/access-control model.
- Vetting third-party LLM providers' data handling. That's a decision each
  user makes when they choose and configure a provider.
