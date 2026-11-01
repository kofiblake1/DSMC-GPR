# Custom SPARTA fix: `fix ave/histo_stations`

Versioned copy of the project's custom fix. The build uses the copy in the SPARTA tree:
`~/sparta-20Jan2025/src/fix_ave_histo_stations.{cpp,h}`, built with `make mpi` (`MAKE/Makefile.mpi`, `-DSPARTA_BIGBIG`).
After editing either copy, keep both identical, and rebuild inside a job.

- **Output format:** see the header comment in `fix_ave_histo_stations.h`.
- **Reader:** `rarefied.io.histo_stations`.
- **Version 2 (2026-10-30):** the `erot NE EMAX` keyword adds per-station, per-half rotational/vibrational
  moments and a 1D erot histogram.
