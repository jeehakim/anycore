# Security Policy

## Supported versions

Security fixes are released for the latest minor version.

## Reporting a vulnerability

Please **do not open a public issue** for security problems.

Report vulnerabilities privately through GitHub:
[**Report a vulnerability**](https://github.com/jeehakim/anycore/security/advisories/new)
(Security tab → Advisories → Report a vulnerability).

Include what you found, how to reproduce it and the impact you expect. You should receive an
acknowledgement within a few days. Once a fix is available, the advisory is published and you
are credited unless you prefer otherwise.

## Scope notes for users

anycore is a library that runs inside your application, so a few responsibilities stay with you:

- **The HTTP server has no authentication.** `app.run()` binds to `127.0.0.1` by default. If you
  bind to `0.0.0.0`, put the service behind an authenticating proxy or add your own middleware
  to the FastAPI app returned by `app.asgi()`.
- **Session ids are caller-supplied.** Anyone who can call your service and knows a session id
  can continue that conversation. Derive session ids from an authenticated identity when
  conversations are private.
- **Tools run with your process's privileges.** Model output decides which tools are called and
  with what arguments. Validate arguments and scope credentials accordingly.
- **Provider error details stay in the server log.** HTTP callers receive the error type and a
  request id; the cloud SDK's message, which can contain account ids, role names and resource
  ARNs, is logged instead. Messages from your own handler's `AnyCoreError`s are passed through,
  so do not put secrets in them.
- **Credentials** are read by the cloud SDKs through their standard chains. anycore does not log,
  store or transmit them.
