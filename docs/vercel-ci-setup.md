# Vercel and CI preparation

This guide describes the current repository at the time of writing. The Vercel
project should use the Next.js app in `code/`. The FastAPI backend needs a
separate reachable service. This guide does not claim either deployment is ready.

## Continuous integration

The GitHub Actions workflow runs Python tests and a frontend TypeScript check
on pull requests and on pushes to main. It uses the checked-in dependency
files and the Node and pnpm versions in `code/.mise.toml`. It does not need an
OpenAI key or a running Ollama server. Existing tests may skip scenarios that
depend on the private source-card cache. Read the job summary for skips.

The CI workflow does not run a production frontend build. The export depends on
the Figma-managed Payload configuration, and the repository's
`docs/web-integration.md` reports that a local build was blocked by missing
platform context. A successful type-check does not establish that Vercel can
build the app. Once the connected environment supports it, add a real production
build and a deployed guest journey.

## Frontend project

1. In Vercel, import this GitHub repository as a Next.js project.
2. Set **Root Directory** to `code`. Keep the project install and build scripts
   from `code/package.json`. The build script invokes `payload build`.
3. Set `COOKMATE_API_URL` to the HTTPS origin of the deployed FastAPI backend.
   It must be reachable from Vercel, not localhost. Do not append
   `/api/cookmate`, which the proxy adds.
4. Set `COOKMATE_PROXY_SECRET` to the same long random value used by the
   backend. It is a server-only secret. Never use a `NEXT_PUBLIC_` prefix.
5. Deploy a preview and inspect its build and runtime logs. Check the exact
   Figma/Payload deployment requirements in the existing project context.
   Figma-managed values and services are not supplied by this repository's
   public environment examples. Do not invent or commit credentials.
6. Check that the proxy forwards requests, guest identity survives subsequent
   requests, and the source images used by the app are available.

The proxy currently calls server-side account code if an account cookie is
present. Guest flows still need a valid proxy secret. The app's actual build and
account/media behaviour outside Figma have not yet been verified.

## Backend deployment prerequisites

The root `pyproject.toml` has a Vercel Python entrypoint, but the current
backend is not ready to serve multi-request sessions on Vercel Functions:

- `src/api/main.py` starts a local Qdrant client and a SQLite-backed graph.
- Active Indian recipe records and optional extras depend on a prepared local
  collection and private caches, which are not automatically provisioned in
  a fresh cloud deployment.
- The active embedding code uses Ollama. A deployed service cannot reach your
  laptop's Ollama unless you explicitly provide a reachable inference service.
- Local SQLite and a local Qdrant directory cannot provide shared dependable
  state across independent Vercel function instances. The temporary filesystem
  can be lost and is not a shared session store.

For an initial demo, use a long-running backend service that can access a
prepared recipe catalog and an embedding service compatible with its vectors.
Maintain a separate guest session per visitor. A backend restart may end guest
sessions when using temporary storage. Protect the backend with the same
`COOKMATE_PROXY_SECRET` as the Next.js proxy. Configure the OpenAI key only on
the backend and set `ENABLE_LLM_FALLBACK=false` if no reachable Ollama
fallback is deployed.

A hosted vector database and shared session/checkpoint store are options if
moving FastAPI to serverless or multiple instances. Adopting them requires code
changes and integration tests. If switching embedding models, rebuild every
queried collection with the same model used for its query embeddings.

Before publicly sharing the demo, confirm the permissions for displaying the
publishers' content and add practical usage limits on the public guest proxy.
OpenAI usage has its own cost. Test the build, catalog readiness, two isolated
guest sessions, retrieval, customization and an entire cooking session on the
deployed environment.
