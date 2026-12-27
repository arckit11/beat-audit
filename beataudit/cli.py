"""Command line entry point."""

import argparse
import subprocess
import sys

from beataudit.config import ROOT
from beataudit.data import confirm
from beataudit.data.download import download
from beataudit.data.stream import stream
from beataudit.data.windows import prepare_all
from beataudit.evals import confirmation, development, without_model
from beataudit.models.predict import predict_development
from beataudit.models.train import train_cnn, train_lightgbm, write_report


def main() -> None:
    parser = argparse.ArgumentParser(prog="beataudit", description="Research project, not a medical device.")
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="download and verify the public databases")
    get.add_argument("databases", nargs="*", help="default: all training and development databases")
    ready = commands.add_parser("prepare", help="check beat counts, then clean and resample")
    ready.add_argument("role", choices=["train", "development"])
    learn = commands.add_parser("train", help="train and score a classifier (E1)")
    learn.add_argument("model", choices=["lightgbm", "cnn"])
    apply = commands.add_parser("predict", help="predict the development recordings")
    apply.add_argument("model", choices=["lightgbm", "cnn"])
    test = commands.add_parser("evaluate", help="development experiments")
    test.add_argument("experiment", choices=["m0", "e2", "e4", "e6"])
    test.add_argument("model", choices=["lightgbm", "cnn"])
    commands.add_parser("select", help="choose the confirmation patients from label files only")
    commands.add_parser("freeze", help="fit M7's prior on all development patients and store it")
    commands.add_parser("confirm", help="the confirmation run: needs a committed preregistration")
    commands.add_parser("explore", help="after the confirmation run: M7 without the classifier")
    commands.add_parser("export-demo", help="write the data of the demo page")
    args = parser.parse_args()
    if args.command == "download":
        download(args.databases or None)
    elif args.command == "prepare":
        counts = prepare_all((args.role,))
        write_report(ROOT / "reports" / "data" / f"{args.role}.json", counts)
        print(counts)
    elif args.command == "train":
        train_cnn() if args.model == "cnn" else train_lightgbm()
    elif args.command == "predict":
        predict_development(args.model)
    elif args.command == "evaluate":
        development.EXPERIMENTS[args.experiment](args.model)
    elif args.command == "select":
        counts = confirm.select()
        write_report(ROOT / "reports" / "confirmation" / "selection.json", counts)
        print(counts)
    elif args.command == "freeze":
        print(confirmation.freeze_priors())
    elif args.command == "confirm":
        stream()
        confirmation.analyse()
    elif args.command == "explore":
        without_model.explore()
    elif args.command == "export-demo":
        subprocess.run([sys.executable, "-m", "scripts.export_demo"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
