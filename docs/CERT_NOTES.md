# CERT r4.2 notes

These notes record adapter assumptions and dataset quirks rather than invented measurements:

- IDs are unique only within each source file, so duplicate detection uses `(source, id)` before the canonical `events` projection.
- `file.csv` rows represent copies to removable media and are normalized to `activity=copy_removable`.
- `http.csv` has no upload/download field; the adapter records only the parsed URL domain.
- `email.csv` contributes `size` and `attachment_count` to `attrs`.
- `psychometric.csv` is not an event log. Optional role/LDAP files are used only when they can be joined by user and are not required for loading.
- The adapter inspects headers at runtime and accepts only the documented columns for each event file.
- Dates are parsed with an explicit CERT-compatible format selected from the observed value, then normalized to timezone-aware UTC.
- The answer key may be absent. When present, the adapter prints insider counts by scenario and does not use labels as event features.

