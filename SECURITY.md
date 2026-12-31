# Security and privacy

- **Offline.** The toolkit makes no network connections and collects no data.
- **No camera access.** It reads only the image files you name.
- **Untrusted images are not guaranteed to be safe.** Files above 64 MB are refused before they
  are decoded. Images above 50 million pixels are refused only *after* OpenCV has decoded them, so a
  small, specially made file can still use a lot of memory. A fault in OpenCV's image decoders would
  also affect this toolkit. Keep OpenCV up to date, and open unknown files only in a sandbox.
- **Settings files** are plain JSON. Unknown keys and invalid values are refused, and
  nothing in them is executed.
- **Error messages** show the file name, not the full path.
- **Photographs of people or private places** are your responsibility. Annotated output
  contains the full original picture.

## Dependency check (31 December 2026)

`pip-audit` reports no known vulnerability in NumPy 2.6.0 or OpenCV 5.1.0.95.

**One open finding: CVE-2026-137940 in Pillow** (GHSA-rr9w-vmjp-9cg9, moderate).

- **Problem:** integer division in `ImageMath` can crash the program.
- **Affected:** all versions up to 13.0.0, the newest release. There is no patched release yet.
- **Use here:** Pillow is optional. Only `scripts/make_figures.py` imports it, to build the
  documentation pictures from this project's own images. `ImageMath` is not used.
- **Remaining risk:** anyone who installs the `demo` or `dev` extras has an affected Pillow in that
  environment. Other code there that uses `ImageMath` on untrusted images could crash.
- **Plan:** raise the version in `requirements-dev.txt` when a patched release appears.

### What the automated check covers

The CI audit job runs on pushes to `main` and on pull requests. It checks the packages pinned in
`requirements.txt` and `requirements-dev.txt`.

- **One exception:** CVE-2026-137940 is the only authorized exception. Every run still prints it.
- **Everything else fails:** any other known vulnerability in the scanned packages fails the job.
- **Not covered:** packages that the pinned packages install themselves (transitive dependencies),
  and other versions that the test jobs may install.

Passing this check does not guarantee that a complete environment is free from vulnerabilities.

## Reporting a problem

To report a security problem, use GitHub's private vulnerability reporting for this
repository, if it is enabled, or open an issue without sensitive details.
