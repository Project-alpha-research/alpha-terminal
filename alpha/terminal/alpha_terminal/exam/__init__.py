"""An exam for the assistant: planted faults in made-up markets, and one real case to its end.

    python -m alpha_terminal.exam prepare FOLDER   makes a made-up terminal, lists the questions
    python -m alpha_terminal.exam read FOLDER      says yes or no for each point of an answer
    python -m alpha_terminal.exam real NAME        looks up one real case in the records

Why it is built this way: the tests of this folder show that the calls work, not that the assistant
uses them well. So a person asks it nine plain questions in the chat of a terminal of their own, and
code reads the saved chats and the run ledger. No model marks an answer, and nothing here asks one:
the same answer always gets the same marks. Each point is a word, a number or a record that must be
there, so a "yes" does not say that the whole answer is good; the text stands beside each "no".

`real` reads the folder that `LSE_TERMINAL_CONFIG_DIR` names, so set it as the terminal in use has
it. The exam is started by hand after a change of the rules or of the model. It is no part of the
check.
"""
