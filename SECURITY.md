# Security Policy

## Reporting a vulnerability

Please report security issues privately via GitHub's "Report a vulnerability"
button under this repo's Security tab, rather than opening a public issue.
You'll get an acknowledgment within a few days.

## Scope and data handling

Modern Recruiter processes candidate resumes — names, emails, phone numbers,
employment history — entirely on the machine it runs on. It does not upload
resume content anywhere except in the text of chat-completion requests to
whichever LLM provider you explicitly configure.

Users of this tool are responsible for the lawful handling of any candidate
data they process with it, in whatever jurisdiction applies to them. This
project provides the tooling; it does not provide legal compliance.

## Supported versions

Pre-1.0: only the latest released version receives security fixes.
