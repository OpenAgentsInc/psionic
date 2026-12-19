# Invariants

Repository-level invariants for `OpenAgentsInc/psionic`. ML, kernel, numerical, and serving invariants live in [psionic/INVARIANTS.md](psionic/INVARIANTS.md).

1. **Acyclic dependency boundary:** `OpenAgentsInc/psionic` depends ONLY on `OpenAgentsInc/coax` (`vendor/coax`). Zero `#load` or `#import_proto` references outside `psionic/`, `proto/`, and `coax/`.
2. **Checked kernels & `#authority` policies:** Every touched `#authority` module passes `coax mutate FILE --changed origin/main` with zero surviving mutants.
3. **Truthful binary releases:** Every published `psionic-sidecar-<version>-<platform>.tar.gz` release asset is cold-built from committed sources with `COAX_CHECK_CACHE=0` and `--no-check-cache` (`psionic/platform/sidecar-release.sh`), verified with `xcrun metal -fsyntax-only` / `lipo` / `file`, bundled with deterministic `coax.trust.v1` `<binary>.trust.json` TCB receipts, and published with `SHA256SUMS.txt` covering both the archive and every `.trust.json` receipt.
4. **Public repository hygiene:** Never commit secrets, credentials, private repository URLs, or licensed third-party assets.
5. **Tools-in-Coax:** Every tracked `.ts`/`.py`/`.js`/`.sh`/`.cjs` file carries a `Firm reason:` header or is listed in `scripts/tools-port.txt` (`coax/web/tool.sh tools-check`).
