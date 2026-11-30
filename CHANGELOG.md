# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

## [0.3.0] – 2026-11-30

### Added

- `--dictionary FILE --display` to listen to and interactively review dictionary
  entries without karaoke highlighting, using single-key controls and a save
  prompt on completion or abort. Edits and the resume point are persisted only
  when saving is confirmed.
- System tray icon for the daemon (`bts daemon start --tray`, `bts daemon
  tray`, or `tray: true` in `btsrc`; needs the new `tray` extra). Its menu runs
  every daemon command, including queue reordering and shutdown.
  While the icon is shown the daemon never shuts itself down for inactivity;
  the countdown starts when the icon is hidden or closed.
- `status` and `list` daemon responses include structured fields (`state`,
  `active`, `queued`, `tasks`, `tray_icons`).

### Changed

- The default inactivity timeout of the daemon (`--timeout`) is now 5 minutes
  instead of 30, and status queries (`status`, `list`, `ping`) no longer
  postpone it.
- The pipelines of every language share one Kokoro model per device, instead
  of loading a copy per language.
- With `--device auto`, the daemon keeps using the GPU once the model is
  loaded there, instead of falling back to the CPU because the model's own
  memory makes the free-memory check fail.
- Interrupting (Ctrl+C) a client that plays audio through the daemon now
  stops the playback; exports keep running.
- `stop` and `next` silence daemon playback immediately.
- Warnings and errors printed while the daemon processes a request reach the
  client's standard error instead of only the daemon log.

### Fixed

- The daemon resolved relative paths (EPUB, output, dictionary, custom voice)
  against its own working directory instead of the client's.
- The inactivity timeout shut the daemon down in the middle of requests that
  ran longer than the timeout.
- Starting a second daemon deleted the socket of the running one; a lock now
  prevents two daemons, and the socket is created with private permissions.
- Output printed by other daemon threads could be sent to the client of the
  active request (stdout was replaced process-wide).
- A client that lost its connection after the daemon accepted its request
  fell back to standalone mode and ran the request a second time.
- `bts daemon start` reported success after only 3 s even when the daemon had
  already exited; it now waits up to 10 s and reports a failed start.
- A client that connected without sending a request kept a daemon thread
  blocked forever.

## [0.2.0] – 2026-11-12

This release adds daemon task management, configurable text pauses, and
automatic device selection to the packaged Python application.

### Added

- Responsive daemon controls and a persistent task queue, including pause,
  resume, stop, `next`, task listing, deletion and reordering.
- `—`, `!` and `?` pause markers, configurable maximum pause duration, and
  configurable ignored strings (including the invisible U+2060 character).
- Automatic device selection: use the GPU when it is available with enough
  free memory, otherwise fall back to the CPU.
- `--version` flag.
- `--ipa [LANG]`: `--analyze` now accepts an optional language code for the
  IPA phoneme lookup, independent of `--lang` (e.g. `--lang es --ipa us` for
  English proper nouns inside a Spanish book).
- `-` as text argument to read standard input explicitly.
- Non-blocking stdin detection (`_stdin_has_data`) so that BTS never hangs
  when run from cron or in the background without a pipe.
- `--display` flag for real-time word highlighting during playback.
- Comprehensive unit-test suite (180 tests, no GPU or network required).
  All heavy dependencies (torch, kokoro, ffplay, ffmpeg, hunspell, ebooklib)
  are replaced by lightweight mocks in `tests/conftest.py`.
- `docs/usage.md` — full Spanish user manual.
- `LICENSE` (MIT).

### Changed

- Section title and body now share a single ffplay/ffmpeg stream, eliminating
  the gap between the title announcement and the body text.
- Section title speed scales with `--speed` (factor `TITLE_SPEED = 0.8`).
- Lazy loading of `torch` and `kokoro`: startup commands (`--help`,
  `--list-voices`, `--section-list`, …) no longer load model weights.

### Fixed

- `--speed` accepted `nan` and `inf`; they are now rejected with a clear error.
- `positive_float` now raises `ArgumentTypeError` with `from None` to avoid
  leaking the internal `ValueError` traceback.
