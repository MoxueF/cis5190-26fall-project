# Commit Guidelines

This project follows [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/).

## Basic Format

```text
<type>(<scope>): <description>
```

- `type` and `description` are required; `scope` is optional.
- Use a colon followed by a space.
- Use lowercase types and short, specific descriptions. Descriptions may be in English or Chinese.
- Keep each commit focused on one clear purpose. Avoid vague messages such as `update` or `change code`.
- For complex changes, add a blank line after the title and explain the reasons and impact in the body. Reference related issues in the footer when applicable.

## Common Types

| Type | Purpose |
| --- | --- |
| `feat` | Add a feature |
| `fix` | Fix a bug |
| `docs` | Update documentation |
| `chore` | Maintain the project or configure tools |
| `refactor` | Restructure code without changing behavior |
| `perf` | Improve runtime performance |
| `test` | Add or update tests |
| `build` | Change dependencies or build configuration |
| `ci` | Update automated workflows |
| `style` | Change formatting without affecting code meaning |

Choose a scope that matches the change, such as `data`, `model`, `eval`, `readme`, `git`, or `repo`.

## Project Examples

```text
feat(model): add baseline classifier
fix(data): handle missing GPS coordinates
docs(readme): explain training steps
chore(git): ignore model checkpoints
```

## Breaking Changes

When a change breaks compatibility with an existing interface or usage, add `!` before the colon or an uppercase `BREAKING CHANGE:` footer, and explain the incompatibility. For example:

```text
refactor(model)!: return numeric class IDs

BREAKING CHANGE: predict now returns integer IDs instead of labels.
```

`!` indicates incompatibility, not the size of a change. Title length and description language are not mandated by the official specification. Conventions such as lowercase types above keep this project consistent.
