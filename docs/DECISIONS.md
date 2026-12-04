# Decision Log

Each decision made while building the project, with the reason, so every choice can be explained in the viva.

| # | Date | Decision | Why |
|---|---|---|---|
| D1 | 5 Dec 2026 | Change project from CBSL daily food prices to district paddy yield (PaddyCast LK) | The paddy data comes as clean official Excel tables (no PDF parsing), covers ~45 years × 25 districts × 2 seasons, links clearly to weather, and has published related work to compare against. |
| D2 | 5 Dec 2026 | Keep the existing repo `ML-Final-assignment` instead of creating a new `paddycast-lk` repo | The repo already existed with history; one repo keeps all commits in one place. |
| D3 | 5 Dec 2026 | Python 3.12 instead of 3.11 | 3.12 is installed locally and supported by every library used and by Streamlit Community Cloud. |
| D4 | 5 Dec 2026 | Commit the small raw source files (DCS Excel, NASA POWER JSON) | They total a few MB. Keeping them makes the dataset rebuildable even if the source websites change. |
