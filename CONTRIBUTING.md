# Contribution guidelines

Contributing to this project should be as easy and transparent as possible, whether it's:

- Reporting a bug
- Discussing the current state of the code
- Submitting a fix
- Proposing new features

## Github is used for everything

Github is used to host code, to track issues and feature requests, as well as accept pull requests.

## Start with an issue

**Every pull request needs an issue first.** The code moves quickly, and a pull request written before the idea is agreed often has to be redone, or conflicts with work already under way. An issue lets us agree what to build and how before anyone writes code.

- **A new feature or a change in behaviour:** open a [feature request](../../issues/new/choose) describing the problem, what you'd like and any alternatives. Wait until it's discussed and the approach is agreed before you start writing code.
- **A bug:** open a [bug report](../../issues/new/choose), even a short one, so the fix has a record of what was wrong.
- **Something already has an issue:** search first. If one exists, comment there rather than opening another. If its approach is already agreed, you can work from it.
- **Check open pull requests too.** If your change would touch the same code as one, say so in the issue before starting.

The pull request then links its issue (`Closes #123`, or `Part of #123` when it's one step of several). Dependabot updates and the maintainer's release PRs are the only exceptions.

## Keep each pull request small

A pull request should do one thing, small enough to review properly in one sitting.

- **One concern per pull request.** Don't mix a feature with a refactor, a rename, reformatting or a dependency bump. Each of those is its own pull request.
- **Aim for a few hundred changed lines of code**, not counting tests and lock files. Past about 500, split it.
- **Ship a big feature as a series.** Agree the steps in the issue, then open one pull request per step, each marked `Part of #123`. Each step should work on its own and leave `next` releasable. For example: the data first, then the view, then editing.
- **A fix found along the way** gets its own issue and pull request, rather than riding along in an unrelated one.

If something can't be split, say why in the issue before starting.

## Opening a pull request

1. Fork the repo and create your branch from `next`. Pull requests go to `next`; `main` only holds the current stable release (only the maintainer's release pull requests, `next` into `main`, target it).
2. Link the issue the pull request is for.
3. If you've changed something, update the documentation.
4. Make sure your code lints (using `scripts/lint`).
5. Test your contribution.
6. If it changes anything you can see (the Occupancy page, a card, the config flow), add screenshots at 1080p (a 1920×1080 window) to the pull request.
7. Issue that pull request!

## Any contributions you make will be under the MIT Software License

In short, when you submit code changes, your submissions are understood to be under the same [MIT License](http://choosealicense.com/licenses/mit/) that covers the project. Feel free to contact the maintainers if that's a concern.

## Report bugs using Github's [issues](../../issues)

GitHub issues are used to track public bugs.
Report a bug by [opening a new issue](../../issues/new/choose); it's that easy!

## Write bug reports with detail, background, and sample code

**Great Bug Reports** tend to have:

- A quick summary and/or background
- Steps to reproduce
  - Be specific!
  - Give sample code if you can.
- What you expected would happen
- What actually happens
- Notes (possibly including why you think this might be happening, or stuff you tried that didn't work)

People *love* thorough bug reports. I'm not even kidding.

## Getting Started

### Development Environment Setup

This project uses a **devcontainer** for a consistent development environment. When you open this repository in VS Code (or another IDE that supports devcontainers), you'll be prompted to reopen the project in a container. **Accept this prompt** - it will automatically:

- Set up the development environment
- Install all dependencies (root project and docs)
- Configure the development tools
- Set up pre-commit hooks

The devcontainer provides a standalone Home Assistant instance running with the included [`configuration.yaml`](./config/configuration.yaml) file, making it easy to test your changes.

### Manual Setup (if not using devcontainer)

If you prefer not to use the devcontainer, you can set up the environment manually:

1. Install [uv](https://github.com/astral-sh/uv) if not already installed
2. Run `scripts/bootstrap` to install all dependencies
3. Activate the virtual environment: `source .venv/bin/activate`

## Use a Consistent Coding Style

This project uses [ruff](https://github.com/astral-sh/ruff) for linting and formatting. Before submitting your changes, run:

```bash
scripts/lint
```

Or manually:
```bash
uv run ruff format .
uv run ruff check . --fix
```

This will automatically format your code and fix any linting issues.

## Test your code modification

This custom component is based on [integration_blueprint template](https://github.com/ludeeus/integration_blueprint).

Run tests using:
```bash
scripts/test
```

Or manually:
```bash
uv run pytest --cov=custom_components/area_occupancy --cov-report=xml --cov-report=term-missing
```

If you changed the frontend, also run its tests (Node's built-in runner, nothing to install):
```bash
node --test tests/frontend/
```

A release carries the page as one bundled file. CI builds and checks that zip for every pull request. To do the same (it installs esbuild from npm):
```bash
scripts/release-zip
```

## Dependencies

We keep dependencies to a minimum, to limit supply-chain risk.

- No runtime npm dependencies.
- One npm dev dependency: esbuild, at an exact version, which bundles the Occupancy page for a release. You don't need it to work on the page: a checkout serves the source as it is. Please don't add others; write minimal code of our own instead.
- Third-party code copied into the repository keeps its LICENSE, records the upstream commit SHA it came from and a short review note, and is updated only by a deliberate pull request.
- Every `uses:` in a GitHub workflow is pinned to a full commit SHA, with the version (or branch) in a trailing comment. Dependabot keeps the pins up to date.

## License

By contributing, you agree that your contributions will be licensed under its MIT License.
