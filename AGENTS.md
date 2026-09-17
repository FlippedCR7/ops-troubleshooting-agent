# Development Instructions

## Python

Project interpreter:

D:\PycharmProjects\ops-troubleshooting-agent\.venv\Scripts\python.exe

## Tests

Run tests with:

D:\PycharmProjects\ops-troubleshooting-agent\.venv\Scripts\python.exe -m pytest -q

Do not call pytest.exe directly.

## Windows Codex environment

The default Codex Windows sandbox may be unable to execute the base Python
installed under the user's profile.

If Python execution fails with "Access Denied", request permission to run
the test command outside the sandbox / with Full Access.

Do not:
- rebuild .venv
- reinstall Python
- modify filesystem ACLs
unless explicitly requested.

## Engineering rules

- Do not call the real DeepSeek API from unit tests.
- Use pytest and unittest.mock for deterministic tests.
- After code changes, run the existing test suite.
- Do not modify unrelated business logic without reporting it first.