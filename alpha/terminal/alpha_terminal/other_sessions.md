# Use ALPHA from another Claude session

ALPHA Terminal answers on this Mac to any Claude session, with the same tools as the assistant in
its panel. A test made there gets its run number in the same ledger, and it counts as a try.

## Connect once

Type this in the Terminal of the Mac. It changes a setting of Claude Code, so do it yourself:

    claude mcp add --transport http --scope user alpha http://127.0.0.1:7787/mcp

It names an address of this Mac and no key. It works only on this Mac, and only while ALPHA
Terminal runs. To undo it:

    claude mcp remove --scope user alpha

## Try it

Start a new session of Claude Code and ask:

    Use the alpha tools. How many runs are in my ledger?

## Tell the session first

The session does not know the rules of the terminal. Paste this before the first test:

    Before you test anything with the alpha tools, run this in run_python and follow what it
    prints: from alpha_terminal.other_sessions import rules; print(rules())

## Which tools

- run_python: all of ALPHA's calls in the list below. It stops after 120 seconds. With `timeout` it
  may take up to 600, so a long test needs timeout=600.
- run_backtest: one rule on one market.
- run_montecarlo: how much of a result may be luck.
- run_walkforward: settings chosen on earlier bars and read on later ones.

## What is different

- In the terminal a card asks you before a file is written. Outside it nobody asks there; Claude
  Code asks with its own question for each tool.
- Every call that tests something counts as a try, wherever it was made.
- Do not run two long tests at the same time. They share one Mac and one ledger.

## What not to do

- Do not open the address to the network.
- Give no key to a session. It needs none.

## ALPHA's calls by your question

In run_python, help() of a call says how to use it.
