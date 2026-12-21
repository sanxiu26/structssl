# StructSSL code and results snapshot

This is a curated snapshot of source code, focused tests and result artifacts.
Manuscript sources, preprint PDFs and manuscript figures are intentionally
excluded; this is not the full working directory.

## Included

- Source modules and focused tests used by the reported MNIST, Fashion-MNIST,
  KMNIST, USPS, CIFAR-10 and SVHN experiments, HOG comparisons and diagnostics.
- Result CSVs and fixed split manifests that support the manuscript.
- `FILE_MANIFEST.txt` enumerates every file in this snapshot.

Absolute local artifact-path columns have been removed from copied result CSVs.
Numeric result fields and split indices are retained.

## Excluded

English and Chinese preprint sources and PDFs, manuscript figures, raw datasets,
checkpoints, saved representations, Python caches, LaTeX build intermediates,
unrelated screening outputs, and incomplete TinyImageNet/COIL screening
artifacts are not included. Dataset files must be obtained from the public
sources cited in the manuscript.

## Validation

From this directory, run the included focused test suite (61 tests) with:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

All 61 tests passed when run from this staged snapshot.

## Publication notes

The source code in this snapshot is licensed under MIT; see `LICENSE`. This
license applies to code only, not figures or third-party datasets. Review the
manifest and repository contents before changing the repository visibility.
