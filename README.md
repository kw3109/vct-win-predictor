# vct-win-predictor - README

# Motivation: 

This is my vct-win-predictor which I plan to develop by hand and program it line by line. Not only will this help me build something really interesting, but I hope to be able to learn a lot through implementation and minimal help. Just me, my brain and online documentation. My goal - build something cool and learn lots! 

# 1. ingest.py:

First module in the pipeline is complete! Honestly, this was pretty quick, albeit it only takes one event page and stores all the data in the database but all the core logic should be correct. The biggest problem I probably faced was trying to understand the logic of scraping and identifying specific elements I want to extract. Using beautiful soup, regex, and soup.find VS soup.select helped a lot. That was probably the main problem I spent most of my time trying to figure out. Building the database was pretty quick and only stopped by a couple of bugs that I faced, like specific syntax for building, but core logic is pretty straightforward. Onwards to the next module!

# 2. train.py:
T3: point-in-time-feature builder
Completed one build feature workflow that returns the difference in map winrate between two teams. Leakage-free feature has been verified by verify(), where only rows before match_date < as_of_date are considered. 

T4: logistic regression model 
Using the sci-kit learn module, a training matrix is built using the database (map_data.db), then 80% of the data is used as the training set and the other 20% as the validation set. fit() then takes the model trained with logistic regression and outputs the predcition, the prediction is compared to the test (holdout set) to compute a log loss. Finally, a random sample of y is used to confirm the validity of the model. Current progression: accuracy is around 50% due to the thin dataset.

T7: After building the first feature, I realised that although the direction was correct, the model did not produce meaningful predictions. Mean log-loss was 0.7004 as compared to coin-flip baseline of 0.6931. However, once the other features were built, the single-holdout log-loss improved to 0.677. However, the evaluation walk-forward CV got worse (0.700 - 0.724). Currently, just testing the code on a small slice of 105 games caused the model to overfit. 

T8: This ticket adds shrinkage and time-decay. Some matches that are dated further back such as in 2023 or 2024 may hold less significance to the prediction due to map pool changes, personell changes, and overall meta shifts. This should be taken into consideration when the model is built. The time-decay is built into the feature builder functions to ensure that every match is properly reflects its weight to the overall prediction. 

# 3. eval.py:
T5: evaluation harness
By using a walk-forward CV method, the whole dataset is used to train and test the model, in order to evaluate the efficacy. Comapring the log loss to a coin flip and the naive baseline, the model is unable to beat either. After changing the fold size and initial training size, and verifying the code, I realised it is simply a feature and not a bug. I also changed the way the folds are sliced by ensuring the mirrored rows are included in each fold to prevent any leakage from training to testing. Due to the point-in-time feature, maps that haven't been played yet simply don't provide any signal, meaning that the dataset is to thin to generate a valuable signal. But the good news is the full workflow of ingest -> store -> train -> evaluate works properly and provides a signal for me to improve on.

# 4. series.py:
T9: series-win math
Converts a per-map win probability into a series win probability, since VCT matches are best-of-N maps (Bo1/Bo3/Bo5). Why is this necessary? For example, if a team has a 60% chance of winning a certain map, what is their chance to win a Bo5? That's basically what series.py answers. Additionally, a Monte Carlo simulation is used to verify the analytic formula I built. 

# 5. cli.py: 
T10: command line entrypoint
This file ties together all three pipeline stages (scraping, training and predicting) into one tool with subcommands. I used Python's argparse module to dispatch the functions based on the word that you type.

# 6. lockbox.py:
T11: Originally, this project was meant to be evaluated against the match results of VCT Masters London 2026 and to evaluate the prediction accuracy of my model. During the training, the model has not touched this data at all, making the test viable and accuracte in order to determine the model's accuracy. After ingesting more data from all Stage 1 events, lockbox.py has now been evaluated leading to a model log-loss of 0.6788 beating both the coinflip baseline and the naive baseline on the held-out international event. 

# Remarks:

Looking back at the whole build, the project went through basically the exact arc I was hoping for: scrape -> store -> point-in-time feature -> model -> evaluate -> improve -> verify against something real. The most interesting turn was T7/T8 vs T11. Adding more features (T7) and then shrinkage/time-decay (T8) genuinely improved and stabilized the model on the walk-forward CV, but it still couldn't beat the naive baseline on the Americas-only dataset. Turns out the ceiling was just data volume: once I ingested all four regions' Stage 1s instead of just Americas, the exact same pipeline beat both the coin-flip and naive baselines on Masters London 2026, a real event it never touched during tuning. The actual bottleneck was having enough matches for the point-in-time stats to mean something.

The other satisfying piece was the leakage discipline holding up the whole way through. Every feature (win rate, round diff, side rates, rolling form, H2H) is built strictly from `date < as_of_date`, and that discipline is what made the lockbox result trustworthy instead of just a lucky number - if any of that had leaked, beating the baseline on a real held-out tournament wouldn't mean anything.

Currently, after everything has been built, it is clear that the model is well calibrated, with the predicitons lining up quite well with each prob range bucket. The problem is that the model doesn't reliabily predict anything with the results staying clustered around 50%. The next step is simply to ingest more data. 
