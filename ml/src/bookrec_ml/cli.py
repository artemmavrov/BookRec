import argparse
import logging
import sys
import warnings
from pathlib import Path

import mlflow
import pandas as pd

from bookrec_ml.config import load_config
from bookrec_ml.registry import CHAMPION

log = logging.getLogger("bookrec_ml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bookrec-ml")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("eda", help="Run EDA and log plots and statistics to MLflow")

    train = commands.add_parser("train", help="Train, evaluate and log runs from the config")
    train.add_argument("runs", nargs="*", help="Run names from the config, all runs by default")

    register = commands.add_parser("register", help="Register the best runs and assign aliases")
    register.add_argument("--top", type=int, default=3)
    register.add_argument("--no-aliases", action="store_true")

    alias = commands.add_parser("alias", help="Manage registered model aliases")
    alias_commands = alias.add_subparsers(dest="alias_command", required=True)
    alias_set = alias_commands.add_parser("set")
    alias_set.add_argument("alias")
    alias_set.add_argument("version")
    alias_delete = alias_commands.add_parser("delete")
    alias_delete.add_argument("alias")

    commands.add_parser("versions", help="Show registered model versions and aliases")

    predict = commands.add_parser("predict", help="Load a model by alias and recommend books")
    predict.add_argument("user_ids", nargs="+", type=int)
    predict.add_argument("--alias", default=CHAMPION)
    predict.add_argument("--k", type=int, default=10)

    serve = commands.add_parser("serve", help="Start the HTTP inference API")
    serve.add_argument("--alias", default=CHAMPION)
    serve.add_argument("--port", type=int, default=8001)
    return parser


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", message=".*Inferred schema contains integer.*")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args()
    config = load_config(args.config)
    if args.command == "serve":
        import uvicorn

        from bookrec_ml.api import create_app

        uvicorn.run(create_app(config, args.alias), host="127.0.0.1", port=args.port)
        return

    mlflow.set_tracking_uri(config.mlflow.tracking_uri)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 60)

    if args.command == "eda":
        from bookrec_ml.eda import run_eda

        run_eda(config)
    elif args.command == "train":
        from bookrec_ml.train import train

        train(config, args.runs)
    elif args.command == "register":
        from bookrec_ml.registry import register

        register(config, args.top, assign_aliases=not args.no_aliases)
    elif args.command == "alias":
        from bookrec_ml.registry import delete_alias, set_alias

        if args.alias_command == "set":
            set_alias(config, args.alias, args.version)
        else:
            delete_alias(config, args.alias)
    elif args.command == "versions":
        from bookrec_ml.registry import versions_table

        print(versions_table(config).to_string(index=False))
    elif args.command == "predict":
        from bookrec_ml.registry import load_by_alias

        model, version = load_by_alias(config, args.alias)
        log.info("Loaded %s version %s via alias %s", version.name, version.version, args.alias)
        frame = model.predict(pd.DataFrame({"user_id": args.user_ids}), params={"k": args.k})
        print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
