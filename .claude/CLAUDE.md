# Project Coding Standards

Use double quotes for strings.
Run `ruff` on code for formatting and linting.
Write docstrings for all classes and functions. Delimit the docstrings with triple double quotes.
Use pathlib.Path for all file and disk operations rather than the os package.
Write unittests in the GWT pattern - **given** a particular setup or scenario, **when** the code is executed or functions are called, **then** we expect and assert specific test results.

# LASER Framework Documentation

Please refer to the following documents for framework-specific guidance:
- **LASER.md**: Contains the LASER Framework API Summary and architecture details
- **STYLE.md**: Contains the LASER Model and Component Implementation Style Guide

When working with LASER models, follow the patterns and conventions described in these documents.
