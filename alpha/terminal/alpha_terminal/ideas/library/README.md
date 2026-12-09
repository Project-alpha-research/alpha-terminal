# The seed library of published ideas

This folder holds ALPHA's starting map of published ideas, as data that ships with the product. A record
tests nothing and writes no ledger row. `alpha-terminal seed-library` writes each record as a short page into
the strategy workspace, folder `alpha-library/`, where the IDE's file tree shows it and the assistant reads it.

`published/` holds 28 hand-checked records (`tier = "checked"`). Each names a paper, states its idea and its
claimed mechanism in our own words, lists the data it needs and its holding clock, says what later work found,
and says whether we can test it today.

`imported/osap/` holds 212 facts-only records (`tier = "imported"`) from the signal table of Open Source
Cross-Sectional Asset Pricing (Andrew Y. Chen and Tom Zimmermann, openassetpricing.com, licence CC BY 4.0). Their
attribution page is `imported/osap/README.md`; every page written from one of them repeats the attribution.
The two tiers never mix, and an imported record is not hand-checked.

Every sentence in a record is in our own words: a paper's abstract or description text is not copied, so a
record is a map to the paper and never a replacement for reading it. A record is a starting point, not
evidence; the evidence is a test written from it and its entry in the ledger.

The command that imported the catalogue is not carried, so the "Refresh" paragraph in `imported/osap/README.md`
is history and the 212 records are fixed at release 2026.10.
