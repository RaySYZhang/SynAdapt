# Contributing to SynAdapt

Thank you for your interest in contributing to **SynAdapt**!

## How to Contribute

1. **Bug Reports & Questions**: Please open a GitHub Issue using the Bug Report template and include your Python/PyTorch version, OS, and minimal reproduction steps.
2. **Feature Requests & Extensions**: Open an Issue describing the proposed dataset, baseline, or analysis extension before submitting a large Pull Request.
3. **Pull Requests**:
   - Fork the repository and create a feature branch from `main`.
   - Keep code clean, modular, and free of hardcoded local paths.
   - Run the unit and contract tests before opening a PR:
     ```bash
     python model/test_core_contracts.py
     python analysis/test_analysis_contracts.py
     ```
   - Ensure no large checkpoints, raw datasets, or `.env` secrets are committed.
