# Security Policy

## Reporting a vulnerability

Please report suspected vulnerabilities **privately** with [GitHub private vulnerability reporting](https://github.com/TimeSeries-AI/AI4TS/security/advisories/new) (**Security → Report a vulnerability**).
If the form is unavailable, write to [wdu@time-series.ai](mailto:wdu@time-series.ai) with the subject **AI4TS security report**. Please do not describe the problem in a public issue or pull request.

Helpful details, if you have them: the AI4TS version or commit, the operating system and Python version, what an attacker can control, and the smallest steps that show the problem. Remove
secrets and private data. Reports in English or Chinese are welcome. We answer on a best-effort basis and agree with you when the details become public.

## Supported versions

Security fixes go into the latest release and the `dev` branch. Please upgrade from older versions.

## Scope

- **In scope:** code execution, access to files or leaks of credentials that AI4TS causes when it reads data, plans or saved results, or when it talks to a Time-Series.AI service; and flaws in its
  packages or release process.
- **Out of scope:** wrong numbers, ordinary errors and files that are too large. Please open a [regular issue](https://github.com/TimeSeries-AI/AI4TS/issues) for these. Report problems of a dependency to its maintainers.
