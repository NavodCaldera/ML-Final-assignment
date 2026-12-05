# Reference table sources

## tax_table.csv: excise duty on motor cars (HS 87.03)

| Gazette | Date | What it contains | Link |
|---|---|---|---|
| Extraordinary 2418/43 | 10 Jan 2025 | Excise (Special Provisions) Act order: Schedule I rates for motor vehicles, effective 11 Jan 2025 | https://www.documents.gov.lk/view/extra-gazettes/2025/1/2418-43_E.pdf |
| Extraordinary 2421/42 | 31 Jan 2025 | Replaces Column IV rates of Schedule I of 2418/43 for electric vehicles (per kW) | https://www.documents.gov.lk/view/extra-gazettes/2025/1/2421-42_E.pdf |
| Extraordinary 2434/04 | 28 Apr 2025 | Amends the 2418/43 / 2421/42 orders for heading 87.03 | https://www.documents.gov.lk/view/extra-gazettes/2025/4/2434-04_E.pdf |

Status on 5 Dec 2026: filled from 2418/43 (PDFs downloaded in a browser by the user, kept git-ignored in `gazettes/`).
2421/42 and 2434/04 change electric-vehicle rows only, which the data does not have; 2421/44 sets the 1 Feb 2025
start; 2421/43 is a customs-duty surcharge, not excise. Hybrid <=1000 cc is a per-unit rate the table cannot hold, so
it is needs_check. A second person should still check each row against the PDF.

## model_specs.csv

Body type and hybrid-only status per model, from the Wikipedia page of each model (linked in the `source_url`
column). Body type is a model-level simplification: a few models (Corolla, Yaris, Civic) were also sold with other
bodies.
