# Rust NLP Tokenizer

This project is a high-performance NLP tokenizer written in Rust and exposed to Python using PyO3. It provides several functions for text cleaning, tokenization, and word counting, with a focus on speed.

## Requirements

*   Python 3.8+
*   Rust (latest stable version recommended)
*   `maturin` for building the Python package from Rust.

You can install the Python build dependencies with:
```bash
pip install -r requirements.txt
```

## Building the Project

To build the Rust extension and create a wheel file that can be installed by Python, run the following command:

```bash
maturin build --release
```

This will create a `.whl` file in the `target/wheels/` directory.

## Installing the Module

You can install the built wheel file using pip:

```bash
pip install target/wheels/rust_nlp_tokenizer-*.whl --force-reinstall
```

## Running Tests

The `test_tokenizer.py` script will install the module and run a series of tests to verify its functionality.

```bash
python test_tokenizer.py
```

## Running the Benchmark

The `benchmark.py` script compares the performance of the Rust tokenizers against pure Python implementations.

```bash
python benchmark.py
```

## Project Structure

-   `src/lib.rs`: The core Rust code for the tokenizer.
-   `Cargo.toml`: Rust dependencies and project configuration.
-   `pyproject.toml`: Python project configuration for `maturin`.
-   `requirements.txt`: Python build dependencies.
-   `test_tokenizer.py`: Python script for testing the tokenizer.
-   `benchmark.py`: Python script for benchmarking the tokenizer.
