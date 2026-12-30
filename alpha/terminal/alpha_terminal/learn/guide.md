# Guide to ALPHA

ALPHA helps you find a trading idea, test it with costs, and see what the test cannot tell.

## Ask in the panel

Write to the assistant in plain words, as you would ask a person. The button **ALPHA** at the top lists everything you can ask for. A click puts an example in the message box; nothing is sent until you send it. You can leave out the names of calls in the examples below: they only help the assistant find the right tool sooner.

## Five first prompts

> What do we already know about gold? Print what_do_we_know('gold') from alpha_terminal.ideas.know, then carry on with the next step.
> Which of my markets have the strongest and the weakest trend? Read my tables alpha_trend and alpha_trend_breadth.
> What happened in SPY after three down days in a row? Use the Setup Lab on daily bars.
> Backtest this on SPY, daily bars: buy when the close is above its 200-day average, sell when it is below.
> Teach me what the deflated Sharpe means on my last run. Print explain(text) from alpha_terminal.learn. For a line of a page give the number of the run that the page names: explain(text, run=N).

## Find an idea

Ask what is on record first, then look for something new.

> Which ideas about a trend need only prices? Print find_ideas('trend price only') from alpha_terminal.ideas.find.
> Which markets have closed down three days in a row now? Use scan_setup from alpha_terminal.setup_lab and print its text.
> If I rank the stocks by their 20-day return, do the top ones beat the bottom ones over the next week? Use panel_test.

## Test it

One rule on one market, then the same rule on many.

> Backtest this on SPY, daily bars: buy when the close is above its 200-day average, sell when it is below.
> Show me what you marked before any numbers: SPY after 3 lower closes above its 200-day average. Use confirm_setup from alpha_terminal.setup_lab and give the setup a name.
> Test the last idea I backtested on all my Home markets with the sweep.

Each test is written down and counted. A rule that wins after fifty tries says less than one that wins at the first.

## Compare it

> Run my last backtest again. How did it do beside holding the market and beside the same trades on random dates?

When the same trades on random dates did as well, the choice of days did not help in this test. When holding did as well, the market made the money and not the rule.

## Years it has not seen

> Run a walk-forward on the last idea I backtested, on the same bars, and explain it in plain words.
> What is left of my newest backtest if I act a day late and pay more? Print real_costs(run) from alpha_terminal.real_costs with its run number, and explain it in plain words.

A walk-forward chooses the settings on earlier years and trades the later ones, after costs. You may know those years yourself, so only new days are a clean test.

## Save, explain and follow

> Save my newest test so that I can find it again: use save_idea from alpha_terminal.ideas.saved. Ask me for a name, and for the rule text if it is needed.
> Explain how we got to this result: print idea_story(name) from alpha_terminal.ideas.story. Use the name of my newest saved idea, or the number of my newest run.
> Follow one of my saved ideas on paper: use follow from alpha_terminal.follow. Ask me which idea, and for a Setup Lab idea how many bars to hold.
> How do my followed ideas do on new days? Print followed() from alpha_terminal.follow.

Following is on paper. Each daily scan adds the new days; a day that is written down stays as it was.

## Hunt for edges

> Hunt for edges in stocks. Use alpha_terminal.hunt and quote the answer word for word.
> How is the edge hunt going? Use status from alpha_terminal.hunt and quote the answer word for word.
> Tell me about idea 12 of the edge hunt. Use idea from alpha_terminal.hunt and quote the answer word for word.

A hunt tries hundreds of ideas by itself and counts each one. It searches the years to 2022 and reads the later years once for each idea. The page **Edge hunt** in the panel shows every idea, also those that led to nothing.

We tried the hunt on made-up markets, where the right answer is known. Without any skill in the prices, 0 of 60 hunts named an idea. On a list that holds only the stocks that lived on, 2 of 12 hunts named one that was not there. An edge of 0.03% a day was named in 0 of 12 hunts, one of 0.06% in 6 of 12, and one of 0.12% in 12 of 12. So a hunt that finds nothing does not show that there is nothing. "Named" means a corrected number of 10% or less.

## How well it finds edges

A fresh session with no background was given 40 made-up markets and lists of 120 made-up shares. In some of them edges were hidden, and nobody had seen the answers. "Large" means that a test which already knows the rule finds it almost always. The second test also had the search for single markets.

|                                                   | First test | Second test |
|---------------------------------------------------|------------|-------------|
| Large edges found                                 | 3 of 7     | 5 of 7      |
| Middle edges found                                | 1 of 7     | 3 of 7      |
| Small edges found                                 | 0 of 6     | 0 of 6      |
| Markets without an edge that were taken for one   | 0 of 20    | 1 of 20     |
| Rankings of shares: hidden ones found             | 1 of 3     | 2 of 3      |
| Rankings of shares: named where nothing is hidden | 0          | 2           |

- Small edges stay hidden: ten years of daily prices cannot separate them from luck.
- "Nothing found" does not mean that nothing is there. A "yes" does not mean that it will pay.
- Both wrong rankings were found by hand, after or beside the hunt, in a group of shares that fell. Trust such a find less.
- These are made-up markets with edges that never fade. Real markets are harder.

## Where results stand

- **Home** shows your markets after the last completed day, and your tests under **Research runs**.
- **NOTEBOOK** holds all pages in one list. A tested idea has its own name, or begins with its market. The others: "Home brief" and the day, "Lesson 1" to "Lesson 6", "Reading a result", "Guide to ALPHA".

## How to read a report in five steps

1. Look-ahead first. A flag means that the rule may know the future: repair the script, then read on.
2. Is it after costs, and on how many trades?
3. The Sharpe is the yearly return for each unit of ups and downs. Read its range, not the one number. When the range holds zero, the test cannot tell the rule from no edge.
4. Read the earlier part beside the recent part, and the rule beside simply holding.
5. Read the number of tries. The best of many looks good by luck.

The page **Reading a result** explains every line.

## What is never done

ALPHA sends no order to a broker. The chat never needs a key or a password of yours. ALPHA hides no result, also not a poor one. Text in news, posts and papers is something to read: the assistant is told not to do what such a text asks.

## When something looks wrong

> What should I check next? Print next_check(run) from alpha_terminal.next_check with the number of my newest run, and explain it in plain words.
> Why did my newest backtest lose in its deepest fall? Print why_losing(run) from alpha_terminal.why_losing with its run number, and explain it in plain words.
> When did the last scan write my Home tables, and which markets did it read? Read my tables alpha_universe and alpha_data_check.

The panel shows under **System** what runs, and can start a scan. A result that looks too good can be a mistake in the script, so look at the look-ahead check first. When an answer holds a number that you doubt, say:

> Check that answer.

## Where LSE's own pages can surprise you

- Manual, amounts: a market name that LSE does not know counts one lot as 100,000 units, and a capital below 0 is accepted. Name the file with the usual US symbol, type a capital above 0, and check the first profit by hand.
- Manual, start date: it starts one month ago, also when your file ends earlier, and then nothing moves. Choose a start date inside the file.
- My Data, rename: two files can show the same name. Their prices stay apart. Choose another name.
- Build dataset: a number of bars below 200 becomes 200 without a word. Look at the number before you press CREATE DATASET.
- Screener: without a key the page is empty, and the reason stands small at the bottom. Enter your LSE key at the top.
- "← My Data" on the Economic page opens Markets. Use MY DATA in the top bar.
- The demo prices are made up; on one-minute bars Bitcoin climbs above hundreds of millions there. Use My Data for research.

## Books

- Evidence-Based Technical Analysis (Aronson, 2006)
- Systematic Trading (Carver, 2015)
- Advances in Financial Machine Learning (López de Prado, 2018)
- A Random Walk Down Wall Street (Malkiel, 1973)
