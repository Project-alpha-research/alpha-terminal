# Guide to ALPHA

ALPHA helps you find a trading idea, test it with costs, and see what the test cannot tell.

## Ask in the panel

Write to the assistant in plain words, as you would ask a person. The button **ALPHA** at the top lists everything you can ask for. A click puts an example in the message box; nothing is sent until you send it.

## Five first prompts

> Which of my markets have the strongest and the weakest trend? Read my tables alpha_trend and alpha_trend_breadth.
> Show me three ideas from alpha-library that I can test on daily bars. Give the source of each.
> What happened in SPY after three down days in a row? Use the Setup Lab on daily bars.
> Backtest this on SPY, daily bars: buy when the close is above its 200-day average, sell when it is below.
> Teach me what the deflated Sharpe means on my last run. Print explain(text) from alpha_terminal.learn. For a line of a page give the number of the run that the page names: explain(text, run=N).

## Where results stand

- **Home** shows your markets after the last completed day, and your tests under **Research runs**.
- **NOTEBOOK** holds all pages in one list. A tested idea has its own name, or begins with its market. The others: "Home brief" and the day, "Lesson 1" to "Lesson 6", "Reading a result".

## How to read a report in five steps

1. Look-ahead first. A flag means that the rule may know the future: repair the script, then read on.
2. Is it after costs, and on how many trades?
3. Read the Sharpe range, not the Sharpe. When it holds zero, the test cannot tell the rule from no edge.
4. Read the earlier part beside the recent part, and the rule beside simply holding.
5. Read the number of tries. The best of many looks good by luck.

The page **Reading a result** explains every line.

## Save and follow an idea

> Save my newest test so that I can find it again: use save_idea from alpha_terminal.ideas.saved. Ask me for a name, and for the rule text if it is needed.

What keeps an idea going stands in the panel under **Follow it**. Only new days can confirm an idea.

## What is never done

ALPHA sends no order to a broker. It reads no key, and you never have to type one into the chat. It hides no result, also not a poor one.

## When something looks wrong

> When did the last scan write my Home tables, and which markets did it read? Read my tables alpha_universe and alpha_data_check.
> What should I check next? Print next_check(run) from alpha_terminal.next_check with the number of my newest run, and explain it in plain words.

The panel shows under **System** what runs, and can start a scan. A result that looks too good can be a mistake in the script, so look at the look-ahead check first.

## Books

- Evidence-Based Technical Analysis (Aronson, 2006)
- Systematic Trading (Carver, 2015)
- Advances in Financial Machine Learning (López de Prado, 2018)
- A Random Walk Down Wall Street (Malkiel, 1973)
