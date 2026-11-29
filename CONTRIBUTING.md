# Contributing to ImageTrace AI

1. Branch from `main` using descriptive names (`feature/<scope>`, `fix/<scope>`).
2. Keep commits small and focused (`feat(restoration): ...`, `fix(api): ...`, `docs(...): ...`).
3. Never commit raw datasets, private user uploads, `.env` secrets, or large binary checkpoints (`.pt`, `.pth`, `.faiss`).
4. Never fabricate metrics, confidence values, or unavailable metadata.
5. Run `pytest tests -v` and `frontend` (`npm run build && npm test`) before opening a pull request.
