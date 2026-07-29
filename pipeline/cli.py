import argparse
from datetime import date

import ingest
import train
import series
from sklearn.linear_model import LogisticRegression

FEATURE_NAMES = ["win_rate_diff", "round_diff", "atk_rate_diff", "def_rate_diff", "form_diff", "h2h"]

# T10: `ingest <event_url> [event_url ...]` — scrape and store one or more VLR event pages
def cmd_ingest(args):
    for url in args.urls:
        webpages = ingest.fetch(url)
        for webpage in webpages:
            results = ingest.extract(webpage)
            ingest.store(results)
        print(f"Ingested {url}")

# T10: `train [--eval]` — train once with a sample prediction, or run the full walk-forward eval
def cmd_train(args):
    if args.eval:
        from eval import run_eval
        run_eval()
    else:
        train.main()

# T10: `predict TEAM1 TEAM2 MAP [--date DATE] [--best-of N]` — fit on all data before --date
# (default: today) and print the map win probability with a per-feature contribution breakdown,
# plus the Bo-N series win probability if --best-of is given
def cmd_predict(args):
    as_of_date = args.date or date.today().isoformat()

    metadata, X, Y, _ = train.matrix()
    model = LogisticRegression(random_state=0, C=train.MODEL_C).fit(X, Y)

    features = train.build_features(args.team1, args.team2, args.map_name, as_of_date)
    map_prob = model.predict_proba([features])[0][1]

    print(f"\n{args.team1} vs {args.team2} on {args.map_name} (as of {as_of_date})")
    print(f"Map win probability for {args.team1}: {map_prob:.3f}\n")

    print("Feature contributions (coefficient x value = contribution to logit):")
    print(f"  {'intercept':16s}: {model.intercept_[0]:+.3f}")
    for name, coef, value in zip(FEATURE_NAMES, model.coef_[0], features):
        print(f"  {name:16s}: {coef:+.3f} x {value:+.3f} = {coef * value:+.3f}")

    if args.best_of:
        series_prob = series.series_win_prob(map_prob, args.best_of)
        print(f"\nBo{args.best_of} series win probability for {args.team1}: {series_prob:.3f}")

def build_parser():
    parser = argparse.ArgumentParser(prog="cli.py", description="vct-win-predictor CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="scrape and store VLR event page(s)")
    ingest_parser.add_argument("urls", nargs="+", help="one or more VLR event match-list URLs")
    ingest_parser.set_defaults(func=cmd_ingest)

    train_parser = subparsers.add_parser("train", help="train the model")
    train_parser.add_argument("--eval", action="store_true", help="run walk-forward CV evaluation instead")
    train_parser.set_defaults(func=cmd_train)

    predict_parser = subparsers.add_parser("predict", help="predict a matchup")
    predict_parser.add_argument("team1")
    predict_parser.add_argument("team2")
    predict_parser.add_argument("map_name")
    predict_parser.add_argument("--date", help="as-of date, ISO-8601 (default: today)")
    predict_parser.add_argument("--best-of", type=int, choices=[1, 3, 5], help="also compute Bo-N series win probability")
    predict_parser.set_defaults(func=cmd_predict)

    return parser

if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
