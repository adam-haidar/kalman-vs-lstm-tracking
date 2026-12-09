# Contributing

Thanks for your interest. Bug reports, questions and pull requests are welcome.

## Reporting a problem

Open an issue with:

- what you ran (command or code snippet),
- what you expected,
- what happened instead, including the full error message,
- your Python version and operating system.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Install the development dependencies:

   ```bash
   pip install -e ".[dev,lstm]"
   ```

3. Make your change. If it fixes a bug or adds a feature, add a test in `tests/`.
4. Check that everything passes:

   ```bash
   ruff check src tests
   pytest
   ```

5. Open a pull request describing what changed and why.

## Scientific changes

If a change affects any reported number (filter tuning, random seeds, training setup), say so in the pull request and include the before and after results.
