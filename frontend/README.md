# ResearchEva workbench

The maintained interface is in `plan5/`. The root URL redirects there. Tasks, progress, reports, and downloads use the `/api` service.

## Development

From this directory:

```bash
npm ci --no-audit --no-fund
npm run dev
```

Open <http://127.0.0.1:5174/plan5/>. Vite binds to loopback and proxies `/api` to port 8010. Set `RESEARCH_EVA_BACKEND_PORT` and `RESEARCH_EVA_FRONTEND_PORT` to use other ports. See the root README for complete backend installation and startup.

```bash
npm run build
```

## Pages

- Home: create an assessment or continue an existing task.
- Workspace: inspect module progress, Research Landscapes, alignment evidence, plans, and reports.
- Task center: browse history, resume tasks, download reports, or delete a task.
- Model connections: manage local credentials, catalogs, connection tests, and per-dimension defaults.

See [interface behavior](plan5/README.md). Interface text and backend prompts use English. New reports request English prose while preserving verbatim quotations, identifiers, and user materials. Historical reports are displayed as stored; the browser does not silently translate archived evidence.
