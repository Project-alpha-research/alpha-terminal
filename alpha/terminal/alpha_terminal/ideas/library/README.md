# The seed library of published ideas

This folder holds ALPHA's starting map of published ideas, as data that ships with the product. A record
tests nothing by itself and writes no ledger row. `alpha-terminal seed-library` writes each record as a short page into
the strategy workspace, folder `alpha-library/`, where the IDE's file tree shows it and the assistant reads it.

`published/` holds the hand-checked records (`tier = "checked"`). Each names a paper or a book, states its idea and its
claimed mechanism in our own words, lists the data it needs and its holding clock, says what later work found,
and says whether we can test it today.

`imported/osap/` holds 212 facts-only records (`tier = "imported"`) from the signal table of Open Source
Cross-Sectional Asset Pricing (Andrew Y. Chen and Tom Zimmermann, openassetpricing.com, licence CC BY 4.0). Their
attribution page is `imported/osap/README.md`; every page written from one of them repeats the attribution.
The two tiers never mix, and an imported record is not hand-checked.

A third tier, private, is for the owner's own ideas. Those records never stand here: they are read at run time
from the shelf in the state folder (`alpha_terminal.ideas.shelf`), and `alpha-terminal add-shelf` puts them there.

Every sentence in a record is in our own words: a paper's abstract or description text is not copied, so a
record is a map to the paper and never a replacement for reading it. A record is a starting point, not
evidence; the evidence is a test written from it and its entry in the ledger.

A record may hold a `[run]` table: its exact rule, what our version does in another way than the source, what
data we hold for it, and the code for one of `setup_lab`, `panel_test` or `sweep`. Loading a record parses that
code and never runs it. `alpha_terminal.ideas.find` has the two calls that use it: `find_ideas("price only")`
lists the ideas that fit, those of the shelf too, and which were tried, and `run_idea("moving-average-trend")` runs one; the tool that
runs it writes the ledger row. Two fields of the table are optional. `family` is `trend`, `ranking`, `setups` or
`calendar`; under a `calendar` idea `run_idea` also prints on how many separate episodes the result rests,
and for `setup_lab` in how many calendar years they fall. `versions`, for `setup_lab` only, lists numbers or texts, the default first; the rule is then
called as `rule(df, version=...)`. `run_idea` prints one line for each version, numbers in the order of size, and for each market when `symbol` is a
list; with one `version` and one market it prints the full text. Three texts with `any` last are a filter: the first is with it, the second its other side, and under the
lines `run_idea` prints the difference of the two. A `data_note` that says "all stocks" makes it point to `group="stocks"` when a
market gives fewer than 10 matches. With `since="1993-01-01"` it uses the long files of this computer, and with
`group="stocks"` it asks one setup of all stocks at once. `alpha/tests/test_library_entries.py` runs the code of every
record that has some. What the scripts share is in `alpha_terminal.ideas.steps`, and the month tables of the ranking
ideas are in `alpha_terminal.ideas.ranks`; a script imports them, and any other name beside `pd` and `np`, itself. `idea_table("trend")` of
`alpha_terminal.ideas.table` runs all scripts of one family on the long files, each beside holding.
