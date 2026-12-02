# Release 0.15.0 — December 2, 2026

Release CI follow-up: install the tested JaegerOS revision before resolving this
module. Fresh GitHub runners failed dependency resolution for the unpublished
framework before considering the bootstrap extra. Runtime/package contents and
the published version tag are unchanged.

Publishes the committed 0.14 development work as distribution 0.15.0. The existing
module wire-contract version remains 2.0.0; no topic migration is introduced by
this release. Voice recognition continues to use the supported JaegerOS slot.

Validation: 64 passed and one skipped under the non-model/non-slow selection.
A clean wheel includes the module manifest and contains no bytecode. This does
not replace the microphone, room and model qualification in
`docs/PRODUCTION_READINESS.md`.
