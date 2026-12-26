# Meadow-View Patchset Instructions

These notes add to the upstream `CLAUDE.md` / `AGENTS.md` in the repository root. Where they conflict, this file wins. Do not edit the upstream files.

## What This Is

A personal patchset on top of Frigate. The goal is to improve function as much as possible without making it a nightmare to rebase regularly.

Branch naming: `meadow-view-v18` is based on the upstream `v0.18.x` release tags.

## Style and Editing

- DO: Minimize edits to upstream files to make rebasing easier
- DO: Put whole new functions in a side-car file (e.g. `frigate/video/detect_mw.py`) and import it from the upstream file
- DO: Make every configuration item opt-in, with a default that matches stock upstream behavior exactly
- DO NOT: Remove functions from upstream files
- DO: Add a brief comment to complex logic
- DO: Group and commit changes by feature, minimizing interactions between unrelated changes
- DO: Commit a feature and its documentation (`MEADOWVIEW_CONFIGURATION.md`, `README.md`) as a single commit, after the user has tested and approved it
- DO: Run `ruff check --fix` and `ruff format` on changed Python files before committing

## Local Testing

- `make local` builds `frigate:latest`; the test instance lives in `~/docker/frigate-dev/` (`docker compose up -d`)
- The container is named `frigate`; use `docker exec frigate <command>` to run commands inside it
- The unauthenticated API is on host port `15000`, e.g. `curl http://localhost:15000/api/version`
