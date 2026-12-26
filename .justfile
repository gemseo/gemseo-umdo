# The recipes use features of just 1.56.0, older versions cannot parse this file.
set minimum-version := "1.56.0"

# The comments inside the recipes are not sent to the shell.
set ignore-comments := true

[windows]
set shell := ["powershell.exe", "-NoLogo", "-Command"]

# Most recipes use the Python version defined by .python-version,
# override it with UV_PYTHON.

# Recursive invocations shall use the very same just binary and justfile.
# PowerShell, the shell under Windows, needs its call operator to run a quoted path.
just := (if os_family() == "windows" { "& " } else { "" }) + quote(just_executable()) + ' --justfile ' + quote(justfile())

# The temporary files and directories removed by the clean recipe.
clean_paths := ".venv .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov diff-cover.html dist site _docs docs/css/gallery docs/docs_tools docs/generated/examples docs/assets/learning_paths.json docs/assets/reading_times.json docs/assets/complexities.json"

[private]
default:
    @{{ just }} --list

# Run the tests
[group('qa')]
test *args:
    uv run pytest {{ args }}

# Run the tests with coverage
[group('qa')]
coverage *args:
    @{{ just }} test --cov --cov-report=xml --cov-report=html --no-cov-on-fail {{ args }}

# Run `diff-cover` to check the coverage of the modified lines, e.g. `just diff-cover upstream/develop`
[group('qa')]
diff-cover compare-branch *args:
    uv run diff-cover coverage.xml --compare-branch {{ compare-branch }} --branch-coverage --fail-under=100 --format=html:diff-cover.html {{ args }}

# Run the coverage and then `diff-cover`, e.g. `just coverage-diff upstream/develop`
[group('qa')]
coverage-diff compare-branch *args:
    @{{ just }} coverage {{ args }}
    @{{ just }} diff-cover {{ compare-branch }}

# Install the git hooks
[group('qa')]
install-hooks:
    uv run --only-group check prek install

# Run the code formatting and checking
[group('qa')]
check *args: install-hooks
    uv run --only-group check prek run --all-files {{ args }}

# Generate the documentation files that Zensical cannot generate itself (gallery, nav, ...), `--no-gallery` skips the examples
[arg("gallery", long="no-gallery", value="--no-gallery")]
[env("DOCSTRING_INHERITANCE_ENABLE", "1")]
[group('doc')]
doc-prebuild gallery="":
    uv run --group doc docs-tools prebuild {{ gallery }}

# Build and serve the documentation, updated when an example or nav.yml changes, `--no-gallery` skips the examples, pass the Zensical options after `--`
[arg("gallery", long="no-gallery", value="--no-gallery")]
[env("DOCSTRING_INHERITANCE_ENABLE", "1")]
[group('doc')]
doc gallery="" *args:
    uv run --group doc docs-tools serve {{ gallery }} -- {{ args }}

# Create and check the PyPI distribution
[group('packaging')]
dist:
    uv build --clear
    uv run --only-group dist check-wheel-contents dist --ignore W002

# Upload the distribution to the package repository
[group('packaging')]
publish: dist
    uv publish

# Update the dependencies and the git hooks
[group('lifecycle')]
update:
    uv lock --upgrade
    uv run --only-group check prek update

# Ensure the project virtualenv is up to date and has the base dependencies
[group('lifecycle')]
install *args:
    uv sync {{ args }}

# Remove the temporary files
[group('lifecycle')]
[unix]
clean:
    rm -rf {{ clean_paths }}
    find . -type d -name __pycache__ -prune -exec rm -rf {} +

# Remove the temporary files
[group('lifecycle')]
[windows]
clean:
    # Skip the missing paths: Remove-Item fails on them even with -ErrorAction Ignore.
    '{{ replace(clean_paths, ' ', "', '") }}' | Where-Object { Test-Path -LiteralPath $_ } | Remove-Item -Recurse -Force
    Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force

# Recreate the project virtualenv from scratch
[group('lifecycle')]
fresh: clean install
