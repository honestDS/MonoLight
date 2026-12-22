# Contributing to MonoLight

Welcome to MonoLight. This guide explains pull request submission and review, and how contributions move through testing and release.

For code style, architecture, development, and testing details, see the [Development Guide](./DEVELOPMENT_GUIDE.md) and [Architecture](./ARCHITECTURE.md).

## Before You Start

- Check existing issues and pull requests to see whether the problem or discussion already exists.
- For substantial new features, changes to existing behavior, or broad refactoring, first discuss the goals and impact in an issue and confirm the direction with a maintainer.
- Small fixes and documentation improvements may be submitted directly as pull requests. Reference any related issue; a new issue is not required for every minor change.

## Branches and Release Process

- `dev` is the development integration branch and the only accepted target for contributor pull requests.
- Maintainers periodically update `test` to a selected version of `dev` for testing.
- `main` is the release branch. Maintainers merge the corresponding changes from `test` only after those changes have passed testing.

```text
Contributor branch → PR → dev → test → main
```

Submit contributor pull requests only to `dev`; maintainers update `test` and `main`. A merge into `dev` means the contribution has been accepted, not that it has been released. Maintainers decide the release schedule. Only changes verified in `test` may enter `main`; subsequent additions to `dev` must go through the same testing process.

## Opening a Pull Request

1. Fork the repository and create a working branch from the latest `dev`.
2. Set the pull request's target branch to `dev`.
3. Keep each pull request focused on one goal and include only the relevant code, tests, documentation, and required assets. Leave out unrelated refactoring, local logs, personal configuration, and draft reports.
4. Use a draft pull request for work in progress, then mark it ready for review when it is complete.

Protect secrets, personal information, and real business data in screenshots, logs, and committed files. Check for accidental sensitive content before submitting.

### Title

Titles must use `type(scope): description`. Use `feat`, `fix`, `docs`, `refactor`, `test`, or `chore` as the type. The scope identifies the feature or module primarily affected, such as `ui` (user interface), `chat` (conversations), `config` (configuration), or `knowledge` (knowledge bases); these examples are not an exhaustive list. Titles and descriptions may be in Chinese or English, as long as they are clear.

Examples:

- `feat(chat): add conversation search`
- `fix(ui): fix the display issue on the settings page`
- `docs(development): expand local development instructions`

### Description

Clearly describe:

- The problem being solved and any related issue, for example, "Related to #123".
- The main changes.
- The affected user workflows and any changes to configuration, APIs, dependencies, or existing data. Include upgrade or migration instructions when an upgrade is involved.
- The verification environment, commands run, and results. Include relevant screenshots or steps for UI changes. For documentation-only changes, describe the text and link checks performed.

## Review and Merge

- Once the relevant automated checks pass and review feedback has been addressed, maintainers decide whether to merge the pull request into `dev`.
- Continue updating the same pull request in response to review feedback. Open a separate issue or pull request for an independent problem.
- Maintainers coordinate updates to `test` and `main`. Contributor attribution is preserved during merging and release.

## License

MonoLight uses the [MIT License](./LICENSE). Contributions are distributed under the project's license.
